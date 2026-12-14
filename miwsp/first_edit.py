"""From two first-turn comparisons to a guarded negative contribution.

For this separate development series, evaluate the calibrated response on
unrelated and applicable controls alongside intervention hits. The default
recipe uses one gate, one up row, and one writing column.
"""

import json
import torch.nn.functional as F
from .common import model_at, torch, OUT, save
from .initial import reader, selector, groups, ELIG, ELIG_DEV
from .directions import inputs, mean_difference, natural_write
from .round8 import set_cell
from .product_paths import output_axes
from .screen import screen
from .weights import Piece


def available(i, index=0):
    entries = json.loads((OUT / "quiet.json").read_text())[str(i)]["quiet"]
    used = {17: [3576, 6053], 27: [4537]}
    return [k for k in entries if k not in used.get(i, [])][index]


def mute(m, i, key):
    j = available(i)
    v = m.model.layers[i].mlp.down_proj.weight[:, j].float()
    return [Piece(key, i, "down", -v, torch.ones(1), column=j)]


def reads(i, kind="exact", rank=0, safe=True, threshold=0.5, mode="initial"):
    k = reader(i, kind, rank, safe)
    start, other = selector(i, kind)
    g = (k - threshold * start - 1.5 * other) * 6 / (1 - threshold)
    if mode == "open":
        g = (k - threshold * start) * 6 / (1 - threshold)
    u = start if mode != "square" else k
    return g, u


def write(m, i, key):
    axes = output_axes(m, i)
    v = axes["res"]
    # Use a common scale for different directions at each site.
    if key == "verb":
        x = mean_difference(inputs(i, "post", ELIG[:1])[0])
    elif key == "object":
        x = mean_difference(inputs(i, "post", ELIG[1:])[0])
    elif key == "verb15":
        x = natural_write(m, 15, 9, "head", ELIG[:1])
    elif key == "initial18":
        x = natural_write(m, 18, 11, "head", ELIG[:1])
    else:
        x = axes[key]
    return -x * (v.norm() / x.norm())


def compile_ops(model, i, gu, v, key):
    g, u = gu
    d = v / float(F.silu(torch.tensor(6.0)))
    scale = 2 ** round(float(torch.log2(d.norm() / u.norm())) * 0.5)
    return set_cell(model, i, available(i), g, u * scale, d / scale, key)


def plans(m):
    out = {}
    for i in (15, 17, 19, 21, 27):
        key = f"first{i}mute"
        out[key] = mute(m, i, key)
        gu = reads(i)
        for direction in ("verb", "h18_11", "initial18", "res", "shuffled"):
            v = write(m, i, direction)
            for gain in (1, 2):
                key = f"first{i}{direction}x{gain}"
                out[key] = compile_ops(m, i, gu, v * gain, key)
    return out


def profile(designs, more=False):
    r = {}
    for i, specs in designs.items():
        x = torch.stack([a[0] for a in specs.values()]).T
        y = torch.stack([a[1] for a in specs.values()]).T
        norm = float(F.silu(torch.tensor(6.0)))
        for group, z in groups(i, more):
            a = F.silu(z.float() @ x) * (z.float() @ y) / norm
            for j, name in enumerate(specs):
                v = a[:, j]
                r.setdefault(name, {})[group] = dict(
                    n=len(v),
                    rms=float(v.square().mean().sqrt()),
                    mean=float(v.mean()),
                    minimum=float(v.min()),
                    maximum=float(v.max()),
                    on=int((v > 0.25).sum()),
                    strong=int((v > 0.75).sum()),
                )
    return r


if __name__ == "__main__":
    m = model_at()
    r = profile(
        {
            i: {
                f"first{i}_{mode}": reads(i, mode=mode)
                for mode in ("initial", "open", "square")
            }
            for i in (15, 17, 19, 21, 27)
        }
    )
    save(OUT / "first-positions.json", r)
    screen(m, plans(m), ELIG_DEV, "first-screen")
