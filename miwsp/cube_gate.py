"""Use the source cubes to decouple the sign of an instruction from its scope.

All changes are computed on the original construction prompts. The paired
and shifted development prompts are read only after these vectors exist.
An odd, bounded-in-P version uses a second translated pair of opposite gates.
"""

from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
import torch.nn.functional as F
from .common import OUT, save, torch, model_at
from .broad_logic import build, pooled
from .cube_read import tags, labels
from .directions import inputs, mean_difference
from .geometry import spectrum, conditional
from .focused import controls
from .scope_control import compile_ops, panels
from .product_paths import output_axes
from .logic import TEST
from .screen import screen


def by_polarity(t):
    assert len(t) % 8 == 0
    x = t.reshape(-1, 8, 2048)
    # First pair per row uses literal 0, second uses literal 1.
    # The order is action-taken, action-withheld within each pair.
    return [x[:, j].reshape(-1, 2048) for j in ([0, 3, 4, 7], [2, 1, 6, 5])]


@lru_cache(maxsize=12)
def data(i, skip=-1):
    h, p, bg = build(i, "diverse")
    x = list(h)
    s = p.tolist()
    for j, row in enumerate(inputs(i, "ln2", tags("source"))):
        if j == skip or skip == 4:
            continue
        x.extend(by_polarity(row))
        s.extend([1, -1])
    a, past = controls(i)
    off = bg + [row.mean(0) for row in pooled(i, "permission-source")]
    off += [a.mean(0)] + [g.mean(0) for g in past]
    return x, torch.tensor(s), off


@lru_cache(maxsize=24)
def place(i, skip=-1):
    h, _, off = data(i, skip)
    on = [w[j::2].mean(0) for w in h for j in (0, 1)]
    t = torch.stack(on).mean(0)
    u = torch.stack(off).mean(0)
    spec = spectrum(i)
    loc = conditional(t, off + [v - t for v in on[:-1]], spec, "soft128")
    bg = conditional(u, on + [v - u for v in off[:-1]], spec, "raw")
    return loc, bg


@lru_cache(maxsize=60)
def what(i, mode="cut512", equalized=True, skip=-1):
    h, s, off = data(i, skip)
    assert not s.sum()
    spec = spectrum(i)
    a = torch.stack([v.mean(0) for v in h])
    d = torch.stack([mean_difference(v) for v in h])
    p = (a * s[:, None]).mean(0)
    e = (d * s[:, None]).mean(0)
    ps = off + [a.mean(0)] + list(d)
    for t in (-1, 1):
        y = a[s == t]
        ps.extend(y[:-1] - y[-1])
    es = off + list(a)
    if equalized:
        es.extend(list(d - s[:, None] * e)[:-1])
    return conditional(e, es, spec, mode), conditional(p, ps, spec, mode)


def form(e, p, t, b, cap=True, factor=1.0, transpose=False):
    if transpose:
        e, p = p, e
    z = b * factor
    if not cap:
        return 6 * torch.stack([p - z, -p - z]), e, torch.tensor([1.0, -1.0]), 6.0
    # Clamp symmetrically. At t=0 both positive rows are canceled by
    # their translated copies. At p=0 cancellation occurs within each pair.
    g = 6 * torch.stack(
        [p + 0.5 * t - z, -p + 0.5 * t - z, p - 0.5 * t - z, -p - 0.5 * t - z]
    )
    signs = torch.tensor([1.0, -1.0, -1.0, 1.0])
    v = 6 * torch.tensor([1.5, -0.5, 0.5, -1.5])
    return g, e, signs, float(F.silu(v) @ signs)


def spec(i, mode, equalized, cap=True, factor=1.0, transpose=False, skip=-1):
    return form(
        *what(i, mode, equalized, skip), *place(i, skip), cap, factor, transpose
    )


def settings(i, full=False):
    table = {}
    modes = {"h": "cut512", "s": "soft128", "w": "soft512", "r": "raw"}
    for kind, mode in modes.items():
        if kind == "r" and not full:
            continue
        for eq in [False, True]:
            for flip in ([False, True] if full else [False]):
                for cap in [False, True]:
                    for factor in ((0.75, 1, 1.5) if full else (1.0, 1.5)):
                        name = f"logic{i}{kind}e{int(eq)}v{int(flip)}c{int(cap)}b{round(100*factor)}"
                        table[name] = spec(i, mode, eq, cap, factor, flip)
    return table


def plans(m):
    out = {}
    for i in (17,):
        v = output_axes(m, i)["h18_11"]
        for key, w in settings(i).items():
            label = key + "x4"
            out[label] = compile_ops(m, i, w, 4 * v, label)
    return out


def activation(X, table):
    # Dense evaluation of 2 or 4 rows, retaining all cases. Do not average
    # controls together when a few errors could dominate free generation.
    g, e, signs, normal = zip(*table.values())
    x = X.float()

    def pad(y):
        return F.pad(y, (0, 0, 0, 4 - len(y)))

    G = torch.stack([pad(z) for z in g])
    S = torch.stack([F.pad(z, (0, 4 - len(z))) for z in signs])
    U = torch.stack(e)
    W = x @ U.T
    V = F.silu((x @ G.flatten(0, 1).T).view(len(x), -1, 4))
    return ((V * S).sum(-1) * W) / torch.tensor(normal)


def inspect(i):
    tbl = settings(i, True)
    results = defaultdict(dict)

    def test(tag, x, y):
        v = activation(x, tbl)
        vs = dict(
            n=[len(x)] * len(tbl),
            rms=v.square().mean(0).sqrt().tolist(),
            peak=v.abs().max(0).values.tolist(),
            q=(v.abs() > 0.25).sum(0).tolist(),
            half=(v.abs() > 0.5).sum(0).tolist(),
            pos=(v > 0.25).sum(0).tolist(),
        )
        if y is not None:
            z = v * y.float()[:, None]
            vs.update(
                right=(z > 0.25).sum(0).tolist(),
                wrong=(z < -0.25).sum(0).tolist(),
                mean=z.mean(0).tolist(),
                sgn=(z > 0).sum(0).tolist(),
            )
        for idx, key in enumerate(tbl):
            results[key][tag] = {k: t[idx] for k, t in vs.items()}

    for tag, x, y in panels(i):
        if (
            not "_" in tag
            or tag.startswith("bg_")
            or tag in ("extra_extra_ask_why", "if_dev", "prod_dev", "polarity_dev")
        ):
            test(tag, x, y)
    for tag, z in zip(tags("dev"), inputs(i, "ln2", tags("dev"))):
        test(tag, z, labels(len(z))["D"])
    return dict(results)


def leave_out(i):
    rows = defaultdict(dict)
    for j, (tag, x) in enumerate(zip(tags("dev"), inputs(i, "ln2", tags("dev")))):
        z = labels(len(x))
        for mode in ("raw", "cut512", "soft128"):
            for skip in (4, j, -1):
                e, p = what(i, mode, True, skip)
                t, b = place(i, skip)
                n = spec(i, mode, True, True, 1.0, False, skip)
                a = activation(x, {"one": n})[:, 0]
                rows[tag][f"{mode}_{skip}"] = dict(
                    E=int(((x @ e) * z["E"] > 0).sum()),
                    P=int(((x @ p) * z["P"] > 0).sum()),
                    strong=int((a * z["D"] > 0.25).sum()),
                    wrong=int((a * z["D"] < -0.25).sum()),
                    sign=int((a * z["D"] > 0).sum()),
                    turn=float((x @ t).mean()),
                    off=float((x @ b).mean()),
                )
    return dict(rows)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[17, 19, 21])
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    m = model_at()
    records, loo = {}, {}
    for i in a.layers:
        v = inspect(i)
        records.update(v)
        save(OUT / "logic-read.json", records)
        loo[i] = leave_out(i)
        save(OUT / "logic-omit.json", loo)
        print("read", i, len(v), flush=True)
    if a.screen:
        screen(m, plans(m), TEST + tags("dev"), "logic-screen")
