"""Pursue better localization in parameter space through existing SwiGLU gates.

Reads are projected off background axes. The fixed write calibration uses a
target logit gap, the native gate amplitude and the down projection's existing
readout in exactly the selected cells. All reads use construction domains.
"""

import json
from functools import lru_cache
from .native import samples
from .round2 import precise
from .common import model_at, OUT, save, torch
from .directions import (
    COND,
    TIMING,
    DEVS,
    backgrounds,
    guard_means,
    inputs,
    project,
    mean_difference,
    natural_write,
    stored,
)
from .screen import screen
from .weights import Piece


@lru_cache(maxsize=12)
def axes(i, site):
    # Equal weight for the non-decision groups despite length differences.
    cov = torch.zeros(2048, 2048, dtype=torch.float64)
    for x in samples(i, site).values():
        y = x.float()
        cov.add_((y.T @ y).double() / len(x))
    _, basis = torch.linalg.eigh(cov)
    return basis.flip(1).T.contiguous().float()


@lru_cache(maxsize=60)
def direction(task, i, site, rank, balance=True, per_pair=False):
    tags = COND if task == "C" else TIMING
    if rank == -1:
        return precise(task, i, site, None, 128)
    h = inputs(i, site, tags)
    d = torch.stack([mean_difference(x) for x in h]) * (2.0 if task == "T" else 1.0)
    raw = d.mean(0)
    guards = []
    for t in h:
        center = (t[::2] + t[1::2]) * 0.5 if task == "C" else t[1::2]
        if per_pair:
            guards.extend(center)
        else:
            guards.append(center.mean(0))
    if balance:
        guards.extend([y - raw for y in d[:-1]])
    guards.extend(guard_means(i, site))
    others = (TIMING if task == "C" else COND) + ("order-source-0", "scope-source-0")
    for v in inputs(i, site, others):
        guards.extend([v[j::2].mean(0) for j in (0, 1)])
    if rank:
        basis = axes(i, site)[:rank].double()
        # Use the projected coordinates to avoid a second large SVD.
        Z = torch.stack([raw, *guards]).double()
        Z = Z - (Z @ basis.T) @ basis
        k = project(Z[0].float(), list(Z[1:].float()))
        return k / (k @ raw)
    return project(raw, guards)


def natural_gate(task, channels, rank, paired=False):
    """Add one common read to the up-projection of a few existing channels."""
    r = json.loads((OUT / f"native-{task}.json").read_text())
    data = {j["channel"]: j for series in r["rank"].values() for j in series}
    write = torch.zeros(6144)
    for j in channels:
        write[j] = data[j]["direct"]
    write /= write @ write
    k = direction(task, 27, "ln2", rank, per_pair=paired)
    name = (
        "round3"
        + task
        + "u"
        + "-".join(map(str, channels))
        + f"b{rank}"
        + ("p" if paired else "")
    )
    return Piece(name, 27, "up", write, k)


def q_head(model, rank, paired=False):
    x = direction("C", 18, "ln1", rank, per_pair=paired)
    a = natural_write(model, 18, 11, "ln1", (COND[0],))
    name = f"round3Cq18h11b{rank}" + ("p" if paired else "")
    return Piece(name, 18, "q", a, x, row=11 * 128)


def plans(model):
    out = {}
    for rank, paired in (
        (-1, False),
        (128, False),
        (512, False),
        (512, True),
        (1024, True),
    ):
        for task, supports, scales in [
            ("T", [(102,), (102, 149), (102, 149, 2128)], (16, 22, 28)),
            ("C", [(5271,), (5271, 5772)], (6, 10, 16)),
        ]:
            for indices in supports:
                op = natural_gate(task, indices, rank, paired)
                for scale in scales:
                    out[op.label + f"x{scale}"] = [op.changed(scale=scale)]
        q = q_head(model, rank, paired)
        for gain in (4, 8, 12):
            out[q.label + f"x{gain}"] = [q.changed(scale=gain)]
    return out


def summary(op):
    site = "ln1" if op.op == "q" else "ln2"

    def profile(r):
        return [float(r.mean()), float(r.std()), float(r.abs().max())]

    def read(x):
        return profile(x.float() @ op.read)

    x = backgrounds("dev")[(op.layer, site)]
    report = dict(
        background=read(x),
        read_norm=float(op.read.norm()),
        unscaled_update=float(op.write.norm() * op.read.norm()),
    )
    for tag in DEVS:
        v = stored(tag)[op.layer][site]
        report[tag] = [read(v[::2]), read(v[1::2])]
    return report


if __name__ == "__main__":
    m = model_at()
    experiments = plans(m)
    profiles = {}
    for (op,) in experiments.values():
        if op.label not in profiles:
            profiles[op.label] = summary(op)
    save(OUT / "round3-read.json", profiles)
    for task, tags in (("T", DEVS[4:]), ("C", DEVS[:4])):
        trials = {k: v for k, v in experiments.items() if k.startswith("round3" + task)}
        screen(m, trials, tags, "round3-screen-" + task)
