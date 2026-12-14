"""Causal probes of equality × polarity. No learned classifier.

Read normalized hidden states. A balance constraint projects off differences
between the group-specific contrasts so that the templates have equal mean
response on the construction examples. Test on other services.
"""

from functools import lru_cache
from .common import OUT, torch, save
from .directions import inputs, mean_difference, project, guard_means, TIMING
from .logic import ALL, POLARITY, TEST, stats
from .native import samples
from .round2 import dominant
from .round3 import axes


def protect(c, guards, i, rank):
    if rank < 0:
        return project(c, guards + dominant(i, "ln2", None, -rank))
    Z = torch.stack([c, *guards]).double()
    if rank:
        b = axes(i, "ln2")[:rank].double()
        Z = Z - (Z @ b.T) @ b
    k = project(Z[0].float(), list(Z[1:].float()))
    return k / (k @ c)


@lru_cache(maxsize=48)
def two_axes(i, rank=128, style="both", panels=tuple(range(8))):
    h = inputs(i, "ln2", [ALL[j] for j in panels])
    p = torch.tensor([POLARITY[k] for k in panels]).float()
    assert p.sum() == 0
    pairs = [v.reshape(-1, 2, 2048).mean(1) for v in h]
    difference = torch.stack([mean_difference(v) for v in h])
    c = torch.stack([v.mean(0) for v in pairs])
    core = c.mean(0)
    P = (c * p[:, None]).mean(0)
    E = (difference * p[:, None]).mean(0)
    background = list(guard_means(i, "ln2"))
    for v in inputs(i, "ln2", TIMING + ("order-source-0", "scope-source-0")):
        background.extend([v[::2].mean(0), v[1::2].mean(0)])
    eg = [*background, *c]
    pg = [*background, core, *difference]
    if style in ("both", "polarity", "paired"):
        for sign in (-1, 1):
            group = c[p == sign]
            pg.extend(group[:-1] - group[-1])
    if style in ("both", "equality", "paired"):
        eg.extend(list(difference - p[:, None] * E)[:-1])
    if style == "paired":
        for a, b in zip(pairs, c):
            eg.extend(a[:-1] - b)
            pg.extend(a[:-1] - b)
    ep = protect(E, eg, i, rank)
    pp = protect(P, pg, i, rank)
    return ep, pp


def detail(i, rank, style, panels):
    e, p = two_axes(i, rank, style, panels)
    scores = {}
    for key, t, x in zip(TEST, POLARITY, inputs(i, "ln2", TEST)):
        E = x @ e
        P = x @ p
        scores[key] = dict(
            E=stats(E * t),
            Pcorrect=int((P * t > 0).sum()),
            Pmean=float((P * t).mean()),
            Pstd=float(P.std()),
            mix=stats(E * P),
        )
    bg = {}
    for key, x in samples(i, "ln2").items():
        E = x.float() @ e
        P = x.float() @ p
        bg[key] = [float(v.square().mean().sqrt()) for v in (E, P, E * P)] + [
            float((E * P).abs().max())
        ]
    return dict(scores=scores, background=bg, norm=[float(e.norm()), float(p.norm())])


def product_details():
    torch.set_num_threads(4)
    data = {}
    for i in (15, 16, 17, 18, 19, 20, 21, 24, 27):
        rows = []
        for rank, style in (
            (-128, "both"),
            (128, "both"),
            (512, "both"),
            (512, "paired"),
            (128, "none"),
            (128, "polarity"),
            (128, "equality"),
        ):
            for desc, panels in [("prior", tuple(range(4))), ("full", tuple(range(8)))]:
                report = detail(i, rank, style, panels)
                data[f"{i}_{rank}_{style}_{desc}"] = report
                if desc == "full":
                    a = report["scores"]
                    r = [
                        sum(v["E"]["correct"] for v in a.values()),
                        sum(v["Pcorrect"] for v in a.values()),
                        sum(v["mix"]["correct"] for v in a.values()),
                    ]
                    rows.append((rank, style[0:2], r))
        save(OUT / "product.json", data)
        print(i, rows, flush=True)


if __name__ == "__main__":
    product_details()
