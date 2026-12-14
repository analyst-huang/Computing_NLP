"""Specificity tests after single-head localization. No loss functions.

Use a subspace of high-variance background reads as a guard. Balance the
independent polarities and phrasings by projecting away contrast differences.
Compare late readout cells to the high-impact head and query edits.
"""

from functools import lru_cache
import json
from .directions import (
    backgrounds,
    guard_means,
    COND,
    TIMING,
    DEVS,
    mean_difference,
    select_site,
    inputs,
    project,
    natural_write,
)
from .weights import Piece
from .common import OUT, torch, save
from .screen import screen


@lru_cache(maxsize=64)
def dominant(i, site, heads, keep):
    if not keep:
        return []
    guard = backgrounds()[(i, site)]
    x = select_site(guard, heads).double()
    # A forward-only change of basis. The directions depend on unrelated
    # construction activations with no target labels or fitted predictor.
    vals, vecs = torch.linalg.eigh(x.T @ x)
    assert vals[-keep] > 0
    return list(vecs[:, -keep:].T.float())


@lru_cache(maxsize=256)
def precise(task, i, site, heads=None, keep=0, balance=True, extra=True):
    cond = task == "C"
    tags = COND if cond else TIMING
    z = inputs(i, site, tags, heads)
    d = torch.stack([mean_difference(x) for x in z]) * (1 if cond else 2)
    mean = d.mean(0)
    axes = [x.mean(0) if cond else x[1::2].mean(0) for x in z]
    axes += [select_site(x, heads) for x in guard_means(i, site)]
    if balance:
        axes.extend([v - mean for v in d[:-1]])
    if extra:
        control = (
            TIMING + ("order-source-0", "scope-source-0")
            if cond
            else COND + ("order-source-0", "scope-source-0")
        )
        for item in inputs(i, site, control, heads):
            axes += [item[j::2].mean(0) for j in (0, 1)]
    axes += dominant(i, site, heads, keep)
    return project(mean, axes)


def head(model, task, i, h, heads, keep, op, balance=True, extra=True):
    site = "ln1" if op == "q" else "head"
    natural = (COND[0],) if task == "C" else ("scope-source-0",)
    write = natural_write(model, i, h, site, natural)
    k = precise(task, i, site, heads, keep, balance, extra)
    row = 0
    if op == "o":
        full = torch.zeros(16, 128)
        full[list(heads)] = k.reshape(len(heads), 128)
        k = full.flatten()
    else:
        row = 128 * h
    code = f"round2{task}{op}{i}h{h}_b{keep}"
    if heads is not None:
        code += "_r" + "-".join(map(str, heads))
    if not balance:
        code += "_raw"
    return Piece(code, i, op, write, k, 1.0, row=row)


def late(task, k, op, keep):
    i = 27
    tag = COND[0] if task == "C" else "scope-source-0"
    desc = json.loads((OUT / f"mlp-{tag}.json").read_text())
    ix = [r["channel"] for r in desc["rank"][:k]]
    x = inputs(i, op, (tag,))[0]
    w = mean_difference(x)
    w2 = torch.zeros_like(w)
    w2[ix] = w[ix]
    read = precise(task, i, "ln2", None, keep)
    return Piece(f"round2{task}{op}{k}_b{keep}", i, op, w2, read)


def plans(m):
    out = {}

    def add(s, scales):
        for scale in scales:
            name = s.label + f"x{scale}"
            out[name] = [s.changed(scale=scale)]

    for task, i, h, heads in [
        ("C", 17, 1, (1,)),
        ("C", 17, 1, (1, 13)),
        ("C", 17, 1, (0, 1, 4, 13)),
        ("T", 17, 4, (4,)),
        ("T", 17, 4, (4, 6)),
        ("T", 17, 4, (3, 4, 5, 6)),
    ]:
        for keep in (0, 32 if len(heads) == 1 else 64):
            add(head(m, task, i, h, heads, keep, "o"), (2, 4, 6))
    for task, i, h in [("C", 18, 11), ("C", 17, 1), ("T", 17, 4), ("T", 22, 3)]:
        for keep in (0, 128):
            add(head(m, task, i, h, None, keep, "q"), (2, 4, 8))
    for task in ("C", "T"):
        for k in (1, 16):
            for op in ("gate", "up"):
                add(late(task, k, op, 128), (1, 2, 4))
    return out


def read_effect(s, split="dev"):
    site = {"gate": "ln2", "up": "ln2", "o": "head", "q": "ln1"}[s.op]
    val = backgrounds(split)[(s.layer, site)].float() @ s.read

    def describe(y):
        return [float(y.mean()), float(y.std()), float(y.abs().max())]

    profiles = {}
    for tag in DEVS:
        z = inputs(s.layer, site, (tag,))[0].flatten(1) @ s.read
        profiles[tag] = [describe(z[j::2]) for j in (0, 1)]
    return dict(
        background=describe(val),
        profiles=profiles,
        norm=float(s.write.norm() * s.read.norm()),
    )


if __name__ == "__main__":
    from .common import model_at

    m = model_at()
    experiments = plans(m)
    profiles = {}
    for (s,) in experiments.values():
        if s.label not in profiles:
            profiles[s.label] = read_effect(s)
    save(OUT / "round2-read.json", profiles)
    print("measured", len(profiles), "reads", flush=True)
    for task, panels in (("C", DEVS[:4]), ("T", DEVS[4:])):
        q = {k: v for k, v in experiments.items() if k.startswith("round2" + task)}
        screen(m, q, panels, "round2-screen-" + task)
