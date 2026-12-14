"""Factorize a single last-position head swap into Q/K/V and source positions."""

import itertools
import time
from argparse import ArgumentParser
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import repeat_kv
from .common import model_at, OUT, save, torch
from .replay import Replay, alt_rows, untouched
from .scan import states, contrast

# Selected head pairs share their K and V weights (grouped-query attention).
HEADS = {
    15: [9, 11],
    16: [0, 1, 4, 8, 9],
    17: [0, 1],
    18: [11],
    19: [6, 7],
    21: [12, 13],
    23: [6, 7],
    24: [6, 7],
}


def att(q, k, v, mask):
    y = F.scaled_dot_product_attention(
        q, repeat_kv(k, 2), repeat_kv(v, 2), attn_mask=mask, scale=128**-0.5
    )
    return y[:, :, 0]


def by_source(p, s, i):
    """Swap all heads' Q,K,V in isolation. Only one later enters the residual."""
    mask = p.inputs["attention_mask"][:, None, None, :].bool()
    kp, vp = p.kv[i]
    q = s["q"][:, :, None].contiguous()
    k = torch.cat((kp, s["k"][:, :, None]), 2)
    v = torch.cat((vp, s["v"][:, :, None]), 2)
    a, b, c = [alt_rows(r) for r in (q, k, v)]
    assert torch.equal(mask, alt_rows(mask))
    all_arms = {}
    for pattern in itertools.product([0, 1], repeat=3):
        x = (a if pattern[0] else q, b if pattern[1] else k, c if pattern[2] else v)
        name = "".join(letter for letter, n in zip("qkv", pattern) if n)
        all_arms[name or "self"] = att(*x, mask)
    assert torch.equal(all_arms["self"], s["head"])
    assert torch.equal(all_arms["qkv"], alt_rows(s["head"]))

    # All earlier keys/values should be identical. Changing a single token
    # only propagates forward. Also measure the edges to later positions.
    t = mask.size(-1)
    rel = (
        torch.arange(t, device=q.device)[None, None, :, None]
        - p.changes[:, None, None, None]
    )
    pre = (rel < 0).expand_as(k)
    assert torch.equal(k[pre], b[pre]) and torch.equal(v[pre], c[pre])
    now = torch.arange(t, device=q.device)[None, None, :, None] == t - 1
    regions = {
        "before": rel < 0,
        "token": rel == 0,
        "later": (rel > 0) & ~now,
        "current": now.expand_as(rel),
    }
    for name, idx in list(regions.items())[1:]:
        all_arms[name] = att(q, torch.where(idx, b, k), torch.where(idx, c, v), mask)
    with torch.no_grad():
        scores = (q.float() @ repeat_kv(k, 2).float().transpose(-1, -2)) * (128**-0.5)
        prob = scores.masked_fill(~mask, -torch.inf).softmax(-1).squeeze(2)
    masses = {name: (prob * idx.squeeze(-1)).sum(-1) for name, idx in regions.items()}
    return all_arms, masses


@torch.inference_mode()
def from_heads(p, all_s, i, heads):
    """Run with replacement values before W_O, otherwise untouched."""
    s = all_s[i]
    b = p.layers[i]
    T, n, h, d = heads.shape
    written = b.self_attn.o_proj(heads.reshape(T, n, h * d))
    mid = s["pre"][None] + written
    x = mid + p.feed(i, mid, untouched)
    z = p.run(start=i + 1, x=x)
    return p.stats(z)


def shapley(arms, kind="fixed"):
    # Mean effect of adding one component under all six orderings.
    y = {k: r[kind][0] for k, r in arms.items()}
    out = {key: 0.0 for key in "qkv"}
    for order in itertools.permutations("qkv"):
        used, old = [], y["self"]
        for part in order:
            used.append(part)
            new = y["".join(k for k in "qkv" if k in used)]
            out[part] += (new - old) / 6.0
            old = new
    assert abs(sum(out.values()) - y["qkv"]) < 1e-5
    return out


@torch.inference_mode()
def trace(model, tag, targets=HEADS):
    t0 = time.perf_counter()
    p = Replay(model, tag)
    all_s = states(tag)
    report = dict(tag=tag, n=p.n, layers={})
    for i, heads in reversed(sorted(targets.items())):
        s = all_s[i]
        arms, masses = by_source(p, s, i)
        layer = {}
        for h in heads:
            m = s["head"][None].repeat(len(arms), 1, 1, 1)
            m[:, :, h, :] = torch.stack([x[:, h] for x in arms.values()])
            r = from_heads(p, all_s, i, m)
            assert torch.equal(r[0], p.original)
            trials = {k: contrast(p, v, p.original, "swap") for k, v in zip(arms, r)}
            layer[h] = dict(
                arms=trials,
                allocation=shapley(trials),
                dynamic_allocation=shapley(trials, "dynamic"),
                mass={
                    k: [float(v[0::2, h].mean()), float(v[1::2, h].mean())]
                    for k, v in masses.items()
                },
                weights={
                    "q_rows": [128 * h, 128 * (h + 1)],
                    "kv_rows": [128 * (h // 2), 128 * (h // 2 + 1)],
                    "o_columns": [128 * h, 128 * (h + 1)],
                },
            )
            print(
                tag,
                f"{i}.{h}",
                "s",
                round(time.perf_counter() - t0, 1),
                "qkv",
                round(trials["qkv"]["fixed"][0], 2),
                "alloc",
                [round(x, 2) for x in layer[h]["allocation"].values()],
                "kv_position",
                [
                    round(trials[k]["fixed"][0], 2)
                    for k in ("token", "later", "current")
                ],
                flush=True,
            )
        report["layers"][i] = layer
        save(OUT / f"routing-{tag}.json", report)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    m = model_at()
    for tag in args.tags:
        trace(m, tag)
