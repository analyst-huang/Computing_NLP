"""Trace the isolated LV_H coefficient to earlier residual writes.

Transfer the read through the actual W_O, W_V and gain of block 17.
At each source offset starting at the observed result token, decompose
the signed LV_H coefficient with the reciprocal RMS averaged over each
aligned 4-tuple. Report normalization, BF16 additions and cast residuals
as separate terms. Retain the effective input of W_V for physical tests.
"""

from argparse import ArgumentParser
from functools import lru_cache
from time import perf_counter
from .common import OUT, WORK, torch, model_at, save
from .cross_terms import which, direct, location
from .value_inputs import dest
from .offset_writers import physical
from .offset_incoming import path
from .free import fingerprint


@lru_cache(maxsize=3)
def contract(m, *, rebuilt=False):
    block = m.model.layers[17]
    e, _, _ = physical(m, rebuilt=rebuilt)
    gain = block.post_attention_layernorm.weight.float()
    rows = (block.self_attn.o_proj.weight.float().T @ (gain * e)).view(16, 128)
    through = torch.einsum(
        "hkd,hk->hd",
        block.self_attn.v_proj.weight.float()
        .view(8, 128, 2048)
        .repeat_interleave(2, 0),
        rows,
    )
    return rows, through


def coefficient(x):
    p = which()
    s = x[p]
    return (s[:, 0] - s[:, 1] - s[:, 2] + s[:, 3]) / 4


def blocks(m, s, inv, c, edge, through):
    t = s["start"]
    p = which()
    assert s["ids"] == c["ids"]
    q, k, v = c["parts"][17]
    y, a, r = direct(q, k, v, edge)
    # Average over independent Q,K donors. Keep the source V identities.
    weights = a.mean((1, 2))[..., t:] * inv[p].mean(1)[:, None, None]

    def pool(w):
        return torch.einsum("bth,bht->bth", w, weights)

    def term(x):
        return pool(coefficient(x))

    norm = m.model.layers[17].input_layernorm
    u = norm.weight.float() * through

    def read(x):
        return x.float() @ u.T

    rx = s["raw"].float()
    denom = (rx.square().mean(-1) + norm.variance_epsilon).rsqrt()
    const = denom[p].mean(1)[:, :, None]

    def decompose(w):
        return pool(coefficient(read(w)) * const)

    values = {"emb": decompose(s["emb"])}
    for i in range(17):
        for k in (f"a{i}", f"d{i}"):
            values[k] = decompose(s[k])
    parts = sum(values.values())
    no_norm = decompose(rx)
    values["addition"] = no_norm - parts
    dynamic = term(read(rx) * denom[:, :, None])
    values["normalization"] = dynamic - no_norm
    inp = term(s["input"][:, t:].float() @ through.T)
    values["gain_round"] = inp - dynamic
    actual = pool(
        torch.einsum("bhn->bnh", (r[:, 0] - r[:, 1] - r[:, 2] + r[:, 3])[..., t:] / 4)
    )
    values["v_round"] = actual - inp
    assert torch.allclose(sum(values.values()), actual, atol=2e-5, rtol=1e-4)
    values["direct_input"] = inp
    values["all"] = actual
    # Effective input per head at the actual attention pattern and RMS.
    diag = torch.stack([a[:, i, i] for i in range(4)], dim=1).flatten(0, 1)[
        p.flatten().argsort()
    ]
    source = s["input"].float()
    z = torch.bmm(diag, source) * inv[:, None, None]
    # Also keep the no-matching-QK condition for V-only contrasts.
    independent = (
        a.mean((1, 2))[:, None]
        .expand(-1, 4, -1, -1)
        .flatten(0, 1)[p.flatten().argsort()]
    )
    u = torch.bmm(independent, source) * inv[:, None, None]
    return values, z, u


def new_cache(tag):
    return WORK / f"value-signals-{tag}.pt"


def stats(x):
    return dict(
        mean=float(x.mean()),
        abs=float(x.abs().mean()),
        by_order=[float(t.mean()) for t in x.chunk(2)],
    )


@torch.inference_mode()
def test(m, tag):
    ref = torch.load(path(tag), weights_only=True, mmap=True)
    n = m.model.layers[17].post_attention_layernorm
    inv = (ref["mid"].float().square().mean(1) + n.variance_epsilon).rsqrt()
    edge, through = contract(m)
    ys, z, u = [], [], []
    now = perf_counter()
    for j in range(0, 384, 16):
        state = torch.load(dest(tag, j), weights_only=True, mmap=True)
        data = torch.load(location(tag, j), weights_only=True, mmap=True)
        a, b, c = blocks(m, state, inv[j : j + 16], data, edge, through)
        ys.append(a)
        z.append(b)
        u.append(c)
        if j % 96 == 0:
            print(tag, j, round(perf_counter() - now, 1), a["emb"].shape)
    expected = torch.load(WORK / f"cross-terms-{tag}.pt", weights_only=True)[17][
        "terms"
    ]["LV_H"]
    lengths = [x["all"].size(1) for x in ys]
    n = min(lengths)
    values = {k: torch.cat([s[k].sum(1) for s in ys]) for k in ys[0]}
    assert torch.allclose(values["all"], expected, rtol=1e-4, atol=2e-5)
    every = {
        j: {k: torch.cat([s[k][:, j] for s in ys]) for k in ys[0]} for j in range(n)
    }
    outputs = {}
    for i in range(16):
        total = {k: stats(y[:, i]) for k, y in values.items()}
        offsets = [
            {k: stats(y[:, i]) for k, y in span.items()} for span in every.values()
        ]
        outputs[i] = dict(total=total, by_offset=offsets)
        if i in (0, 1, 2, 9, 10):
            top = sorted(
                [
                    (k, round(v["mean"], 4))
                    for k, v in total.items()
                    if k not in ("direct_input", "all")
                ],
                key=lambda t: -abs(t[1]),
            )
            print(
                tag,
                i,
                round(total["all"]["mean"], 4),
                top[:6],
                [round(v["all"]["mean"], 3) for v in offsets],
            )
    torch.save(
        dict(
            effective=torch.cat(z),
            independent=torch.cat(u),
            values=values,
            offsets=every,
            edge=edge,
            through=through,
        ),
        new_cache(tag),
    )
    save(
        OUT / f"value-sources-{tag}.json",
        dict(
            heads=outputs,
            lengths=lengths,
            maximum=float((values["all"] - expected).abs().max()),
            n=96,
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("keys", nargs="+", choices=("source", "dev"))
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for k in a.keys:
        test(m, k)
        assert f == fingerprint(m)
