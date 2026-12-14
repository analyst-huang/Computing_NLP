"""Who actually compares the two values? Cross Q, K and V sources.

For each of 96 quartets (service, order, proposed value and polarity
fixed), use all four matched prefixes independently as donors to the
query, all keys, and all values. The final position has no masked keys.
Calculate all 64 direct outputs into one physical up row for all heads
of blocks 16 and 17. The diagonal recovers the four observed writes.

The two bits are L (tested value) and V (observed value). H is used for
the value STREAM where V would be ambiguous. Under tying all three donor
identities, exactly 16 odd/odd Walsh terms alias to the LV interaction.
"""

from argparse import ArgumentParser
import math
from .common import torch, model_at, OUT, save, WORK
from .cross_cache import location, repeat_kv
from .offset_incoming import path
from .offset_writers import physical
from .role import MOVES, factors
from .free import fingerprint
from itertools import product


def which():
    z = factors(16)
    rows = torch.arange(16)[(z["L"] > 0) & (z["V"] > 0)]
    panel = torch.stack(
        [
            rows ^ d
            for d in (
                0,
                MOVES["tested"],
                MOVES["observed"],
                MOVES["tested"] ^ MOVES["observed"],
            )
        ],
        1,
    )
    assert torch.equal(panel.flatten().sort().values, torch.arange(16))
    assert all(
        torch.equal(z[k][panel], z[k][panel][:, :1].expand_as(panel))
        for k in ("P", "F")
    )
    return panel


def transform():
    # q first, v last in row-major order. Codes 0=++,1=-+,2=+-,3=--.
    t = torch.tensor(
        [[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]]
    ).float()
    old = torch.einsum("iq,jk,rv->ijrqkv", t, t, t).reshape(64, 64)
    assert torch.equal(old.T @ old, torch.eye(64) * 64)
    labels = {}
    for i, (q, k, v) in enumerate(product(range(4), repeat=3)):
        if q ^ k ^ v != 3:
            continue
        name = "+".join(
            mode + "_" + s
            for s, g in zip("QKH", (q, k, v))
            if (mode := ["", "L", "V", "LV"][g])
        )
        labels[name] = i
    assert len(labels) == 16
    return old, labels


def direct(q, k, v, out):
    p = which()
    queries = q.float().squeeze(2)[p]
    keys = repeat_kv(k, 2).float()[p]
    attention = torch.einsum("bqhd,bkhnd->bqkhn", queries, keys)
    a = torch.softmax(attention / math.sqrt(128), dim=-1)
    values = repeat_kv(v, 2).float()
    decoded = torch.einsum("ihnd,hd->ihn", values, out)[p]
    y = torch.einsum("bqkhn,bvhn->bqkvh", a, decoded)
    return y, a, decoded


def diagonal(y):
    ii = torch.arange(4)
    return torch.stack([y[:, i, i, i] for i in ii], 1)


def components(y):
    t, names = transform()
    z = torch.einsum("rk,bkh->brh", t, y.flatten(1, 3)) / 64
    check = torch.einsum("rk,brh->bkh", t, z)
    assert torch.allclose(y.flatten(1, 3), check, rtol=1e-4, atol=2e-5)
    eligible = {k: z[:, i] for k, i in names.items()}
    diag = torch.einsum("bqh,q->bh", diagonal(y), t[3, :4]) / 4
    assert torch.allclose(sum(eligible.values()), diag, rtol=1e-4, atol=2e-5)
    return eligible


def interval(a, v, inv, positions):
    # Attribute each term by the place values are read FROM. A crossed
    # key may have redistributed weights over all positions.
    q = positions["tested"]
    t = positions["observed"]
    n = a.size(-1)
    assert q < t
    chunks = {
        "before": (0, q),
        "test": (q, q + 1),
        "middle": (q + 1, t),
        "result": (t, t + 1),
        "tail": (t + 1, n - 1),
        "last": (n - 1, n),
    }
    ans = {}
    for name, (l, r) in chunks.items():
        y = torch.einsum("bqkhn,bvhn->bqkvh", a[..., l:r], v[..., l:r])
        ans[name] = components(y * inv)
    return ans


def summary(x):
    return {
        label: dict(
            mean=float(col.mean()),
            mean_abs=float(col.abs().mean()),
            positive=int((col > 0).sum()),
            by_order=[float(t.mean()) for t in col.chunk(2)],
        )
        for label, col in x.items()
    }


@torch.inference_mode()
def analyze(m, tag):
    ref = torch.load(path(tag), weights_only=True, mmap=True)
    e, _scale, _round = physical(m)
    norm = m.model.layers[17].post_attention_layernorm
    gain = e * norm.weight.float()
    inv = (ref["mid"].float().square().mean(1) + norm.variance_epsilon).rsqrt()
    p = which()
    report = {}
    raw = {}
    for layer in (16, 17):
        out = m.model.layers[layer].self_attn.o_proj.weight
        w = (out.float().T @ gain).view(16, 128)
        actual = ref[f"a{layer}"].float().reshape(-1, 16, 128)
        target = torch.einsum("bhd,hd->bh", actual, w)
        values = []
        ranges = []
        diag = []
        for j in range(0, 384, 16):
            c = torch.load(location(tag, j), weights_only=True, mmap=True)
            y, a, read = direct(*c["parts"][layer], w)
            im = inv[j : j + 16][p].mean(1).reshape(-1, 1, 1, 1, 1)
            z = components(y * im)
            spans = interval(a, read, im, c["pos"])
            for key in z:
                assert torch.allclose(
                    z[key], sum(r[key] for r in spans.values()), atol=1e-5, rtol=1e-4
                )
            values.append(z)
            ranges.append(spans)
            diag.append(diagonal(y).reshape(16, 16)[p.flatten().argsort()])
        joint = {k: torch.cat([v[k] for v in values]) for k in values[0]}
        d = (torch.cat(diag) - target) * inv[:, None]
        ratio = float(d.norm() / (target * inv[:, None]).norm())
        assert ratio < 0.015
        full = (target * inv[:, None]).view(24, 16, 16)[:, p].reshape(96, 4, 16)
        wanted = (full[:, 0] + full[:, 3] - full[:, 1] - full[:, 2]) / 4
        joint["diagonal"] = sum(joint.values())
        joint["measured"] = wanted
        joint["normalizer_and_rounding"] = wanted - joint["diagonal"]
        section = {}
        for name in ranges[0]:
            section[name] = {
                k: torch.cat([s[name][k] for s in ranges]) for k in values[0]
            }
        heads = {}
        for j in range(16):
            t = summary({k: x[:, j] for k, x in joint.items()})
            sorted_terms = sorted(
                [(round(v["mean"], 4), k) for k, v in t.items() if k in values[0]],
                key=lambda x: -abs(x[0]),
            )
            if j in (0, 1, 4, 9, 10):
                print(
                    tag,
                    layer,
                    j,
                    round(t["measured"]["mean"], 4),
                    sorted_terms[:5],
                    flush=True,
                )
            breakdown = {
                s: summary({k: x[:, j] for k, x in u.items()})
                for s, u in section.items()
            }
            heads[j] = dict(components=t, spans=breakdown)
        report[layer] = dict(
            heads=heads,
            n=96,
            relative_error=ratio,
            max=float(d.abs().max()),
            rms=float(d.square().mean().sqrt()),
        )
        raw[layer] = dict(terms=joint, spans=section)
    torch.save(raw, WORK / f"cross-terms-{tag}.pt")
    return report


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "keys", nargs="+", choices=("source", "dev", "wrapper", "literal", "symbol")
    )
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for key in a.keys:
        save(OUT / f"cross-terms-{key}.json", analyze(m, key))
        assert f == fingerprint(m)
