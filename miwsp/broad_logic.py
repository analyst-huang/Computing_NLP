"""Separate conditional truth from permission to perform an operation.

Earlier failure: a condition can introduce a request to ask a question.
Permission to make another tool call is then absent even when the condition
is true. Contrast the new decision means against such non-action clauses.
The transfer wordings in read_shift and all confirmation inputs are excluded.
"""

from collections import defaultdict
from functools import lru_cache
import torch.nn.functional as F
from .common import torch, WORK, OUT, save, model_at
from .logic import ALL, TEST, POLARITY
from .directions import inputs, mean_difference, guard_means, TIMING
from .permission import SIGNS
from .read_shift import prompts
from .round8 import compile_ops
from .native import samples
from .product import protect
from .product_paths import output_axes
from .screen import screen


@lru_cache(maxsize=14)
def cached(panel):
    cases = prompts(panel)
    data = torch.load(WORK / ("drift-" + panel + ".pt"), mmap=True, weights_only=True)
    assert data["ids"] == [c.uid for c in cases]
    return cases, data


def pooled(i, panel):
    assert panel in ("vary-source", "permission-source")
    cases, data = cached(panel)
    groups = defaultdict(list)
    point = data[str(i) + "_ln2"]
    for j, c in enumerate(cases):
        if panel == "vary-source":
            assert c.group.endswith("_on") == bool(c.calls) == (j % 2 == 0)
        k = int(c.group.split("_")[1])
        groups[k].append(point[j])
    assert sorted(groups) == list(range(8))
    return [torch.stack(groups[k]).float() for k in range(8)]


@lru_cache(maxsize=24)
def build(i, width="diverse"):
    pos = inputs(i, "ln2", ALL)
    signs = list(POLARITY)
    if width == "diverse":
        pos.extend(pooled(i, "vary-source"))
        signs.extend(SIGNS)
    elif width != "seed":
        raise KeyError(width)
    polarity = torch.tensor(signs).float()
    assert not polarity.sum()
    background = guard_means(i, "ln2").copy()
    extra = [
        t.mean(0)
        for t in inputs(i, "ln2", TIMING + ("order-source-0", "scope-source-0"))
    ]
    extra.extend([x.mean(0) for x in samples(i, "ln2").values()])
    return pos, polarity, background + extra


@lru_cache(maxsize=36)
def veto(i, width, permission=True):
    pos, _, bg = build(i, width)
    if permission:
        bg = bg + [x.mean(0) for x in pooled(i, "permission-source")]
    on = [x[j::2].mean(0) for x in pos for j in (0, 1)]
    ref = torch.stack(bg).mean(0)
    k = protect(ref, [v - ref for v in bg[:-1]] + on, i, 0)
    return k


@lru_cache(maxsize=120)
def semantics(i, width, rank, style="balanced"):
    h, p, bg = build(i, width)
    d = torch.stack([mean_difference(t) for t in h])
    centers = torch.stack([t.mean(0) for t in h])
    P = (centers * p[:, None]).mean(0)
    E = (d * p[:, None]).mean(0)
    eg = bg + list(centers)
    pg = bg + [centers.mean(0)] + list(d)
    # This projection does not force each individual case onto a label.
    # It removes variation between role means across phrasings.
    if style in ("balanced", "p_only"):
        for sign in (1, -1):
            a = centers[p == sign]
            pg.extend(a[:-1] - a[-1])
    if style in ("balanced", "e_only"):
        eg.extend(list(d - p[:, None] * E)[:-1])
    return protect(E, eg, i, rank), protect(P, pg, i, rank)


def gates(i, width, rank, style, permission=True, swap=False):
    e, p = semantics(i, width, rank, style)
    b = veto(i, width, permission)
    if swap:
        e, p = p, e
    return torch.stack((p - b, -p - b)) * 6, e, torch.tensor(6.0)


def specs(i, full=False):
    data = {}
    for width in ("seed", "diverse"):
        for rank in (0, 128, 512):
            for use in (False, True):
                for style in (("balanced", "p_only") if full else ("balanced",)):
                    for swap in ((False, True) if full and use else (False,)):
                        name = (
                            f"wide{i}{width[0]}b{rank}{style[0]}g{int(use)}s{int(swap)}"
                        )
                        data[name] = gates(i, width, rank, style, use, swap)
    return data


def readings(designs):
    report = {}
    for i, defs in designs.items():
        a, b, e = [
            torch.stack(z).T.contiguous()
            for z in zip(*[(g[0], g[1], u) for g, u, _ in defs.values()])
        ]

        def observe(t, scope, role=None, polarity=None):
            x = t.float()
            g1 = x @ a
            g2 = x @ b
            k = x @ e
            val = (F.silu(g1) - F.silu(g2)) * k / 6
            P = (g1 - g2) / 12
            B = -(g1 + g2) / 12
            for j, key in enumerate(defs):
                r = val[:, j]
                z = dict(
                    n=len(x),
                    rms=float(r.square().mean().sqrt()),
                    peak=float(r.abs().max()),
                    n_active=int((r.abs() > 0.25).sum()),
                    offset=float(B[:, j].mean()),
                    mean=float(r.mean()),
                    positive=int((r > 0.25).sum()),
                    negative=int((r < -0.25).sum()),
                )
                if role is not None:
                    z.update(
                        correct=int((role * r > 0.25).sum()),
                        wrong=int((role * r < -0.25).sum()),
                    )
                    if polarity is not None:
                        pol, eq = (
                            (k[:, j], P[:, j])
                            if key.endswith("s1")
                            else (P[:, j], k[:, j])
                        )
                        z.update(
                            P=int((polarity * pol > 0).sum()),
                            E=int((role * polarity * eq > 0).sum()),
                            product=int((role * P[:, j] * k[:, j] > 0).sum()),
                        )
                report.setdefault(key, {})[scope] = z

        for panel in (
            "shift-dev",
            "extra",
            "xdev",
            "if_dev",
            "prod_dev",
            "polarity_dev",
            "paraphrase",
            "available",
        ):
            if not (WORK / f"drift-{panel}.pt").exists():
                continue
            cs, d = cached(panel)
            x = d[f"{i}_ln2"]
            role = torch.tensor([1.0 if c.calls else -1.0 for c in cs])
            if panel == "shift-dev":
                from .read_shift import INVERSE

                polarity = torch.tensor(
                    [-1.0 if c.group.split("_")[1] in INVERSE else 1.0 for c in cs]
                )
                observe(x, panel, role, polarity)
            else:
                observe(x, panel)
            indices = defaultdict(list)
            for j, c in enumerate(cs):
                indices[c.group].append(j)
            for group, ix in indices.items():
                observe(x[ix], panel + "_" + group)
        dev = torch.cat(inputs(i, "ln2", TEST))
        response = (1 - 2 * (torch.arange(len(dev)) % 2)).float()
        observe(dev, "dev", response, torch.tensor(POLARITY).repeat_interleave(48))
        for key, x in samples(i, "ln2").items():
            observe(x, "bg_" + key)
    return report


def plans(m):
    configs = {}
    for i in (17, 19):
        axis = output_axes(m, i)["h18_11"]
        for key, z in specs(i).items():
            label = key + "x4"
            configs[label] = compile_ops(m, i, z, axis * 4, label)
    return configs


if __name__ == "__main__":
    m = model_at()
    views = {i: specs(i, True) for i in (17, 19)}
    save(OUT / "wide-read-early.json", readings(views))
    screen(m, plans(m), TEST, "wide-screen")
