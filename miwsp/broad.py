"""Test whether broader dependency and literal controls transfer across services."""

from functools import lru_cache
from collections import defaultdict
from .common import model_at, torch, WORK
from .round2 import dominant
from .round3 import axes, natural_gate
from .directions import guard_means, inputs, project, COND, TIMING, DEVS
from .selective import cell, selectors
from .relocate import location
from .offtarget import check
from .screen import screen


@lru_cache(maxsize=1)
def observations():
    source = torch.load(WORK / "stress-timing-source.pt", mmap=True, weights_only=True)
    means = defaultdict(list)
    for g, x in zip(source["groups"], source["ln2"]):
        means[g.removeprefix("hard_")].append(x.float())
    return {k: torch.stack(v).mean(0) for k, v in means.items()}


@lru_cache(maxsize=12)
def broad(kind, rank):
    means = observations()
    z = inputs(27, "ln2", TIMING)
    want = [v[::2].mean(0) for v in z]
    guards = [v[1::2].mean(0) for v in z]
    guards += list(guard_means(27, "ln2"))
    others = COND + ("order-source-0", "scope-source-0")
    for v in inputs(27, "ln2", others):
        guards.extend([v[::2].mean(0), v[1::2].mean(0)])
    active = [
        "same_as",
        "match",
        "reported",
        "dependent_no_pronoun",
        "defer",
        "if",
        "report",
    ]
    direct = sorted(set(means) - set(active))
    assert len(direct) == 8
    guards.extend([means[k] for k in direct])
    if kind in ("weak", "all"):
        want.extend([means[k] for k in ("same_as", "reported", "defer")])
    if kind == "all":
        want.extend([means[k] for k in ("match", "dependent_no_pronoun", "if")])
    raw = torch.stack(want).mean(0)
    guards.extend([w - raw for w in want[:-1]])
    if rank < 0:
        guards.extend(dominant(27, "ln2", None, -rank))
    else:
        basis = axes(27, "ln2")[:rank].double()
        Z = torch.stack([raw, *guards]).double()
        Z = Z - (Z @ basis.T) @ basis
        guards = list(Z[1:].float())
        raw = Z[0].float()
    return project(raw, guards)


def plans(m):
    ops = {}
    t, b = selectors()
    j = location()
    for kind in ("controls", "weak", "all"):
        for rank in (-128, 128, 512):
            k = broad(kind, rank)
            stem = f"round6{kind}b{rank}"
            for strength in (18, 24):
                name = stem + f"u{strength}"
                op = natural_gate("T", (102,), -1).changed(
                    label=name, read=k, scale=strength
                )
                ops[name] = [op]
            for threshold, strength in [(0.2, 24), (0.4, 24), (0.4, 32)]:
                name = stem + f"g{int(10*threshold)}s{strength}"
                ops[name] = cell(m, j, k, t, b, strength, threshold, label=name)
    return ops


if __name__ == "__main__":
    m = model_at()
    candidates = plans(m)
    screen(m, candidates, DEVS[4:], "round6-screen-T")
    check(m, "timing", "dev", candidates, "round6")
