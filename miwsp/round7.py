"""Test directed query reinforcement under a change of conditional language."""

from functools import lru_cache
from .common import model_at, torch, OUT, save
from .round2 import dominant
from .round3 import axes, q_head
from .directions import (
    guard_means,
    inputs,
    mean_difference,
    project,
    backgrounds,
    TIMING,
)
from .screen import screen
from .logic import ALL, TEST, stats


@lru_cache(maxsize=16)
def varied(rank, balanced, group="mixed", i=18):
    indices = {
        "mixed": list(range(8)),
        "earlier": list(range(4)),
        "new": list(range(4, 8)),
        "except": [0, 1, 2, 3, 6, 7],
        "positive": [0, 2, 4, 7],
    }[group]
    h = inputs(i, "ln1", [ALL[j] for j in indices])
    d = torch.stack([mean_difference(t) for t in h])
    contrast = d.mean(0)
    excluded = [t.mean(0) for t in h]
    if balanced:
        excluded.extend([v - contrast for v in d[:-1]])
    excluded.extend(guard_means(i, "ln1"))
    for t in inputs(i, "ln1", TIMING + ("order-source-0", "scope-source-0")):
        excluded.extend([t[::2].mean(0), t[1::2].mean(0)])
    if rank < 0:
        return project(contrast, excluded + dominant(i, "ln1", None, -rank))
    basis = axes(i, "ln1")[:rank].double()
    Z = torch.stack([contrast, *excluded]).double()
    Z = Z - (Z @ basis.T) @ basis
    k = project(Z[0].float(), list(Z[1:].float()))
    return k / (k @ contrast)


def plans(m):
    out = {}
    q = q_head(m, -1)
    out["round3Cq18h11b-1x8"] = [q.changed(scale=8)]
    for rank, p in ((512, False), (512, True)):
        q0 = q_head(m, rank, p)
        out[q0.label + "x12"] = [q0.changed(scale=12)]
    assert torch.allclose(q.read, varied(-128, True, "earlier"), rtol=2e-3, atol=2e-6)
    for group in ("mixed", "new", "except"):
        for mode in (False, True):
            for rank in (-128, 512):
                k = varied(rank, mode, group)
                name = f"round7{group}b{rank}m{int(mode)}"
                for g in (8, 16):
                    if group != "mixed" and g == 16:
                        continue
                    tag = name + f"x{g}"
                    out[tag] = [q.changed(label=tag, read=k, scale=g)]
    return out


def read_details(ops):
    survey = {}
    for k, (op,) in ops.items():
        r = {}
        for tag, t in zip(TEST, inputs(18, "ln1", TEST)):
            r[tag] = stats(t @ op.read)
        v = backgrounds("dev")[18, "ln1"].float() @ op.read
        r["background"] = [float(v.mean()), float(v.std()), float(v.abs().max())]
        r["norm"] = float(op.read.norm())
        survey[k] = r
    return survey


if __name__ == "__main__":
    m = model_at()
    ops = plans(m)
    save(OUT / "round7-read.json", read_details(ops))
    screen(m, ops, TEST, "round7-screen-C")
