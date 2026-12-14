"""Compile a product of two contrasts into a pair of SwiGLU units.

SiLU(x) - SiLU(-x) = x. With the same up row, opposite gate rows,
and opposite down columns, two cells implement a signed product. The
separate guarded design suppresses both gates outside result contexts.
"""

from functools import lru_cache
import json
from .common import model_at, torch, save, OUT
from .logic import ALL, TEST
from .directions import inputs, guard_means, project, TIMING
from .native import samples
from .product import two_axes
from .product_paths import output_axes
from .weights import Piece
from .screen import screen
import torch.nn.functional as F


@lru_cache(maxsize=24)
def inhibit(i, mode="guard"):
    targets = inputs(i, "ln2", ALL)
    means = [x[j::2].mean(0) for x in targets for j in range(2)]
    rest = [x.mean(0) for x in samples(i, "ln2").values()]
    rest.extend(guard_means(i, "ln2"))
    rest.extend(x.mean(0) for x in inputs(i, "ln2", TIMING))
    if mode == "fixed":
        rest += means
        means = []
    elif mode == "strict":
        means = [v for x in targets for v in (x[::2] + x[1::2]) / 2]
    raw = torch.stack(rest).mean(0)
    return project(raw, [g - raw for g in rest[:-1]] + means)


def suppress(i, mode):
    if mode == "open":
        return torch.zeros(2048), 0
    if mode == "threshold":
        return 0.4 * inhibit(i, "fixed"), 0.4
    if mode == "both":
        return inhibit(i) + 0.25 * inhibit(i, "fixed"), 0.25
    if mode == "strict":
        return inhibit(i, "strict"), 0.0
    if mode == "guard":
        return inhibit(i), 0.0
    raise ValueError(mode)


def read(i, rank, style, mode, swap=False, panels=tuple(range(8))):
    e, p = two_axes(i, rank, style, panels)
    if swap:
        e, p = p, e
    neg, b = suppress(i, mode)
    alpha = 6.0
    g = torch.stack([p - neg, -p - neg]) * alpha
    normal = F.silu(torch.tensor(alpha * (1 - b))) - F.silu(
        torch.tensor(-alpha * (1 + b))
    )
    return g, e, normal


def response(x, g, e, n):
    z = F.silu(x.float() @ g.T)
    return (z[:, 0] - z[:, 1]) * (x.float() @ e) / n


def quiet(i):
    return json.loads((OUT / "quiet.json").read_text())[str(i)]["quiet"][:2]


def set_cell(m, i, j, g, u, d, key):
    one = torch.ones(1)
    b = m.model.layers[i].mlp
    items = []
    for op, v in (("gate", g), ("up", u), ("down", d)):
        w = getattr(b, op + "_proj").weight
        if op == "down":
            t = Piece(key + "_down", i, op, v - w[:, j].float(), one, column=j)
        else:
            t = Piece(key + "_" + op, i, op, one, v - w[j].float(), row=j)
        items.append(t)
    return items


def compile_ops(m, i, z, output, key, cells=None):
    g, e, n = z
    cells = quiet(i) if cells is None else cells
    assert len(set(cells)) == 2
    d = output / n
    power = round(float(torch.log2(d.norm() / e.norm())) * 0.5)
    scale = 2**power
    arms = []
    for j, c in enumerate(cells):
        arms += set_cell(
            m, i, c, g[j], e * scale, d * (1 - 2 * j) / scale, key + f"_{c}"
        )
    return arms


def plans(m, full=False):
    choices = {}
    i = 17
    stem = "round8"
    w = output_axes(m, i)
    for rank, style, mode in [
        (512, "both", "open"),
        (512, "paired", "open"),
        (512, "both", "guard"),
        (512, "paired", "guard"),
        (512, "both", "both"),
        (512, "paired", "strict"),
        (1024, "both", "guard"),
        (1024, "paired", "guard"),
    ]:
        z = read(i, rank, style, mode)
        root = f"{stem}i{i}b{rank}{style[0]}{mode}"
        for gain in (2, 4):
            key = root + f"x{gain}"
            choices[key] = compile_ops(m, i, z, w["h18_11"] * gain, key)
    z = read(i, 512, "both", "guard")
    for axis in ("res", "q21_12", "h21_12", "h21_13", "h17_1", "shuffled"):
        key = f"{stem}i{i}v{axis}"
        choices[key] = compile_ops(m, i, z, w[axis] * 4, key)
    key = "round8mute"
    choices[key] = []
    for j in quiet(i):
        down = m.model.layers[i].mlp.down_proj.weight[:, j].float()
        choices[key].append(Piece(key, i, "down", -down, torch.ones(1), column=j))
    return choices


def examine(i, rank, style, mode):
    g, e, n = read(i, rank, style, mode)
    a = {}
    for key, x in samples(i, "ln2").items():
        v = response(x, g, e, n)
        a[key] = [float(v.square().mean().sqrt()), float(v.abs().max())]
    readings = []
    for v in inputs(i, "ln2", TEST):
        y = response(v, g, e, n)
        readings.append(
            dict(
                right=int((y[::2] > 0).sum() + (y[1::2] < 0).sum()),
                pos=float(y[::2].mean()),
                neg=float(y[1::2].mean()),
                max=float(y.abs().max()),
            )
        )
    return dict(g=g.norm(dim=1).tolist(), e=float(e.norm()), bg=a, dev=readings)


@torch.inference_mode()
def main():
    m = model_at()
    reports = {}
    for rank in (512, 1024):
        for style in ("both", "paired"):
            for mode in ("open", "guard", "threshold", "both", "strict"):
                code = f"{rank}_{style}_{mode}"
                r = examine(17, rank, style, mode)
                reports[code] = r
                print(
                    code,
                    sum(v["right"] for v in r["dev"]),
                    round(max(v[0] for v in r["bg"].values()), 4),
                    round(max(v[1] for v in r["bg"].values()), 4),
                    flush=True,
                )
    save(OUT / "round8-reads.json", reports)
    screen(m, plans(m), TEST, "round8-screen-C")


if __name__ == "__main__":
    main()
