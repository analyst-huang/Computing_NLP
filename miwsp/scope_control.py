"""A response-limited version of the product in two or four low-activity units.

The permission examples supply negative scope. No case or label at test
time is used by the weights. A fourth-order interaction is not required:
the difference of two translated ramps bounds the gate contribution.
"""

from collections import defaultdict
from functools import lru_cache
import json
import torch.nn.functional as F
from .common import model_at, WORK, OUT, save, torch
from .broad_logic import build, pooled, cached, semantics, veto
from .round8 import set_cell
from .product import protect
from .product_paths import output_axes
from .native import samples
from .logic import TEST
from .directions import inputs
from .screen import screen


@lru_cache(maxsize=24)
def permission(i, width):
    conditions, _, bg = build(i, width)
    bg = bg + [x.mean(0) for x in pooled(i, "permission-source")]
    on = [x[j::2].mean(0) for x in conditions for j in (0, 1)]
    t = torch.stack(on).mean(0)
    return protect(t, [x - t for x in on[:-1]] + bg, i, 0)


def gates(i, width, rank, style, factor, capped):
    e, p = semantics(i, width, rank, style)
    b = veto(i, width) * factor
    reads = [6 * (p - b), 6 * (-p - b)]
    weights = [1.0, -1.0]
    if capped:
        t = permission(i, width)
        reads.extend([reads[0] - 6 * t, reads[1] - 6 * t])
        weights.extend([-1.0, 1.0])
    result = torch.stack(reads), e, torch.tensor(weights)
    norm = float(
        (F.silu(torch.tensor([6.0, -6.0, 0.0, -12.0])[: len(reads)]) * result[2]).sum()
    )
    return (*result, norm)


@lru_cache(maxsize=8)
def settings(i):
    plans = {}
    for rank in (512, 1024):
        for style in ("balanced", "p_only"):
            for factor in (1.0, 1.5, 2.0):
                for cap in (False, True):
                    name = f"scope{i}r{rank}{style[0]}f{int(factor*10)}c{int(cap)}"
                    plans[name] = gates(i, "diverse", rank, style, factor, cap)
    return plans


def compile_ops(m, i, spec, output, name):
    rows, e, signs, n = spec
    d = output / n
    scale = 2 ** round(float(torch.log2(d.norm() / e.norm())) * 0.5)
    ops = []
    cells = json.loads((OUT / "quiet.json").read_text())[str(i)]["quiet"]
    for j, g, f in zip((0, 1, 4, 5), rows, signs):
        ops += set_cell(m, i, cells[j], g, e * scale, d * f / scale, name + f"_{j}")
    return ops


def plans(m):
    result = {}
    for i in (17, 19):
        axis = output_axes(m, i)["h18_11"]
        for name, spec in settings(i).items():
            key = name + "x4"
            result[key] = compile_ops(m, i, spec, 4 * axis, key)
    return result


def response(h, spec):
    g, e, s, n = spec
    x = h.float()
    return (F.silu(x @ g.T) @ s) * (x @ e) / n


def panels(i):
    dev = torch.cat(inputs(i, "ln2", TEST))
    yield "same", dev, 1 - 2 * (torch.arange(len(dev)) % 2)
    for tag in (
        "shift-dev",
        "extra",
        "xdev",
        "if_dev",
        "prod_dev",
        "polarity_dev",
        "paraphrase",
        "available",
    ):
        if not (WORK / f"drift-{tag}.pt").exists():
            continue
        cs, rec = cached(tag)
        r = rec[f"{i}_ln2"]
        role = torch.tensor([1.0 if z.calls else -1.0 for z in cs])
        yield tag, r, role
        categories = defaultdict(list)
        for j, z in enumerate(cs):
            categories[z.group.removesuffix("_skip").removesuffix("_act")].append(j)
        for group, js in categories.items():
            yield tag + "_" + group, r[js], role[js]
    for key, x in samples(i, "ln2").items():
        yield "bg_" + key, x, None


def diagnostic(i):
    result = defaultdict(dict)
    for tag, x, sign in panels(i):
        for key, op in settings(i).items():
            v = response(x, op)
            r = dict(
                n=len(x),
                maximum=float(v.abs().max()),
                rms=float(v.square().mean().sqrt()),
                positive=int((v > 0.25).sum()),
                negative=int((v < -0.25).sum()),
                over=int((v.abs() > 1.5).sum()),
            )
            if sign is not None:
                r.update(
                    strong=int((v * sign > 0.25).sum()),
                    wrong=int((v * sign < -0.25).sum()),
                    mean=float((v * sign).mean()),
                )
            result[key][tag] = r
    return dict(result)


if __name__ == "__main__":
    m = model_at()
    sources = {}
    for i in (17, 19):
        sources.update(diagnostic(i))
        save(OUT / "scope-read.json", sources)
    screen(m, plans(m), TEST, "scope-screen")
