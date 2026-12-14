"""Separate writing a comparison from inheriting it.

Contract each receiver through W_O, W_V, the LN gain, and through original
attention heads or MLP columns at each earlier position. Use orthogonality
on the complete (tested L, observed V) quartet, all other factors fixed.
For the SiLU * up product separate pre-existing agreement in either factor
from cross-terms. All ranks are derived on construction and held fixed.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from .common import torch, model_at, save, OUT
from .free import fingerprint
from .value_sources import (
    coefficient,
    contract,
    location,
    which,
    direct,
    dest,
    new_cache,
    path,
)
from .value_units import storage, LAYERS
import torch.nn.functional as F

HEADS = [1, 9, 0, 2]
PARTS = [
    "from_gate",
    "from_up",
    "L_gate_V_up",
    "V_gate_L_up",
    "new_in_gate",
    "round_cast",
    "round_product",
]


def factors(x):
    a, b, c, d = x[which()].unbind(1)
    return (
        (a + b + c + d) * 0.25,
        (a - b + c - d) * 0.25,
        (a + b - c - d) * 0.25,
        (a - b - c + d) * 0.25,
    )


def parts(gate, up, prod):
    act = F.silu(gate).float()
    a, l, v, eq = factors(act)
    u, lu, vu, eu = factors(up.float())
    g = gate.float()
    h, x, y, e = factors(g)
    pp = F.silu(h + x + y)
    pn = F.silu(h + x - y)
    np = F.silu(h - x + y)
    nn = F.silu(h - x - y)
    new = (pp - pn - np + nn) * 0.25
    fp = coefficient(F.silu(g))
    expected = coefficient(prod.float())
    residual = expected - (eq * u + a * eu + l * vu + v * lu)
    return dict(
        from_gate=(fp - new) * u,
        from_up=a * eu,
        L_gate_V_up=l * vu,
        V_gate_L_up=v * lu,
        new_in_gate=new * u,
        round_cast=(eq - fp) * u,
        round_product=residual,
    )


def group_weights(m, tag, j, edge, inv):
    s = torch.load(dest(tag, j), weights_only=True, mmap=True)
    c = torch.load(location(tag, j), weights_only=True, mmap=True)
    _, a, _ = direct(*c["parts"][17], edge)
    r = which()
    ln = m.model.layers[17].input_layernorm
    denominator = (s["raw"].float().square().mean(-1) + ln.variance_epsilon).rsqrt()
    scale = denominator[r].mean(1)[:, None, :] * inv[r].mean(1)[:, None, None]
    return a.mean((1, 2))[:, HEADS, s["start"] :] * scale


def projections(m):
    w, t = contract(m)
    d = m.model.layers[17].input_layernorm.weight.float() * t[HEADS]
    matrices = {}
    for layer in LAYERS:
        b = m.model.layers[layer]
        matrices[f"a{layer}"] = d @ b.self_attn.o_proj.weight.float()
        matrices[f"d{layer}"] = d @ b.mlp.down_proj.weight.float()
    return w, matrices


def collector(weights, mat):
    def combine(x):
        # b=quartet, t=position, h=receiving head, i=source channel
        return torch.bmm(weights, x) * mat[None]

    return combine


@torch.inference_mode()
def run(m, tag):
    raw = torch.load(path(tag), weights_only=True, mmap=True)
    norm = m.model.layers[17].post_attention_layernorm
    inv = (raw["mid"].float().square().mean(1) + norm.variance_epsilon).rsqrt()
    ref = torch.load(new_cache(tag), weights_only=True, mmap=True)["values"]
    edge, matrices = projections(m)
    obs = defaultdict(list)
    errors = {}
    timer = perf_counter()
    for j in range(0, len(inv), 16):
        w = group_weights(m, tag, j, edge, inv[j : j + 16])
        x = torch.load(storage(tag, j), weights_only=True, mmap=True)["data"]
        for key, mat in matrices.items():
            project = collector(w, mat)
            value = project(coefficient(x[key].float()))
            if key.startswith("a"):
                value = value.view(4, len(HEADS), 16, 128).sum(-1)
            else:
                i = key[1:]
                items = parts(x["g" + i], x["u" + i], x[key])
                grouped = torch.stack([project(items[t]) for t in PARTS])
                assert torch.allclose(grouped.sum(0), value, atol=1e-5, rtol=1e-4)
                obs["terms" + i].append(grouped)
            obs[key].append(value)
        if j % 96 == 0:
            print(tag, j, round(perf_counter() - timer, 1), flush=True)
    results = {
        k: torch.cat(x, 1 if k.startswith("terms") else 0) for k, x in obs.items()
    }
    for key in matrices:
        e = results[key].sum(-1) - ref[key][:, HEADS]
        assert e.abs().max() < 0.01
        errors[key] = dict(
            rms=float(e.square().mean().sqrt()),
            peak=float(e.abs().max()),
            mean=float(e.mean()),
        )
    return results, errors


def ranks(s):
    table = {}
    for key, x in s.items():
        if key.startswith("terms"):
            continue
        mean = x.mean(0)
        size = x.shape[-1]
        selection = {h: {} for h in HEADS}
        for j, h in enumerate(HEADS):
            generator = torch.Generator().manual_seed(91368 + int(key[1:]) * 17 + h)
            z = mean[j]
            order = z.argsort(descending=True, stable=True)
            for n in ([1, 4] if size == 16 else [1, 4, 16, 64]):
                selection[h]["top" + str(n)] = order[:n].tolist()
                selection[h]["neg" + str(n)] = order[-n:].tolist()
                selection[h]["random" + str(n)] = torch.randperm(
                    size, generator=generator
                )[:n].tolist()
        table[key] = selection
    return table


def describe(z):
    return dict(
        mean=float(z.mean()),
        absolute=float(z.abs().mean()),
        positive=int((z > 0).sum()),
        order=[float(v.mean()) for v in z.chunk(2)],
    )


def describe_all(x, r):
    out = {}
    for key, info in r.items():
        out[key] = {}
        is_gate = key[0] == "d"
        for j, h in enumerate(HEADS):
            t = {}
            for name, idx in [("all", None), *info[h].items()]:

                def total(x):
                    return x[:, j].sum(-1) if idx is None else x[:, j, idx].sum(-1)

                t[name] = describe(total(x[key]))
                if is_gate:
                    y = x["terms" + key[1:]]
                    t[name]["terms"] = {k: describe(total(a)) for k, a in zip(PARTS, y)}
            out[key][h] = t
    return out


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for key in (["source", "dev"] if a.dev else ["source"]):
        xx, err = run(m, key)
        if key == "source":
            r = ranks(xx)
        result = describe_all(xx, r)
        for k, h in [("d13", 1), ("a15", 1), ("d15", 9), ("d16", 9), ("a14", 1)]:
            d = result[k][h]
            print(
                key,
                k,
                h,
                r[k][h]["top4"],
                [(n, round(d[n]["mean"], 5)) for n in ("all", "top1", "top4")],
                [
                    (t, round(y["mean"], 4))
                    for t, y in d["all"].get("terms", {}).items()
                ],
            )
        save(
            OUT / f"unit-paths-{key}.json",
            dict(selection=r, stats=result, sender_errors=err),
        )
        assert fingerprint(m) == f
        del xx
