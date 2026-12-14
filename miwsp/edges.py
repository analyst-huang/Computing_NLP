"""Route an upstream write directly into one later query.

The recipient's key/value states (including the current position), its
residual and its other heads stay untouched until the output projection.
The edge score is measured by running all subsequent blocks normally.
"""

import time
from argparse import ArgumentParser
import torch.nn.functional as F
from transformers.models.qwen3.modeling_qwen3 import rotate_half
from .scan import states, contrast
from .routing import from_heads
from .replay import Replay, alt_rows
from .common import OUT, torch, model_at, save, resources

RECEIVERS = [(17, 1), (18, 11), (21, 12), (21, 13), (24, 6)]
KEY_GROUPS = [(15, 16), (17, 18), (19, 20), (21, 23)]


def senders(p, ref, until):
    """Compute changes to individual writes in the recipient residual frame."""
    v = {}
    for i in range(until):
        s = ref[i]
        heads = s["head"]
        x = heads[None].repeat(16, 1, 1, 1)
        ix = torch.arange(16)
        x[ix, :, ix, :] = alt_rows(heads).transpose(0, 1)
        a = p.layers[i].self_attn.o_proj(x.flatten(-2))
        for h in range(16):
            v[(i, h)] = a[h].float() - s["att"].float()
        v[(i, "M")] = alt_rows(s["mlp"]).float() - s["mlp"].float()
        v[(i, "A")] = alt_rows(s["att"]).float() - s["att"].float()
    return v


def query(p, i, h, inputs):
    """Qwen projection, learned q normalization and rotation at the same index."""
    layer = p.layers[i]
    a = layer.self_attn
    w = a.q_proj.weight[h * 128 : (h + 1) * 128]
    q = a.q_norm(F.linear(layer.input_layernorm(inputs), w))
    cos, sin = (r.transpose(0, 1) for r in p.rope)
    return q * cos + rotate_half(q) * sin


def get_kv(p, i, h, original):
    k, v = p.kv[i]
    l = h // 2
    k = torch.cat((k[:, l], original["k"][:, l, None, :]), 1)
    v = torch.cat((v[:, l], original["v"][:, l, None, :]), 1)
    return k, v, p.inputs["attention_mask"][:, None, None, :].bool()


def tokens(p, k, q, mask):
    """Descriptive FP32 attention probabilities. Replay itself uses BF16 SDPA."""
    t, _ = resources()
    a = torch.einsum("rnd,ntd->rnt", q.float(), k.float()) / (128**0.5)
    a = a.masked_fill(~mask[:, 0, 0][None], -torch.inf).softmax(-1)
    diff = a[0, ::2] - a[1, ::2]
    # Only group positions by token id for this description.
    x = p.inputs["input_ids"][::2]
    accum = torch.zeros((3, 151936))
    for row, z in enumerate((a[0, ::2], a[1, ::2], diff)):
        accum[row].scatter_add_(0, x.flatten(), z.flatten() / len(x))
    ids = accum[2].abs().topk(10).indices
    return [
        dict(id=int(j), token=t.decode([int(j)]), mass=accum[:, j].tolist())
        for j in ids
    ]


@torch.inference_mode()
def one(p, ref, diff, receiver, take=9, specific=None):
    i, h = receiver
    x = ref[i]["pre"]
    # The difference of two independently rounded sublayer outputs is injected
    # into the captured input in FP32 and rounded once when read by RMSNorm.
    inputs = {"self": x, "query": alt_rows(x)}
    for (j, l), v in diff.items():
        if j < i:
            inputs[f"{j}.{l}"] = (x.float() + v).to(x)
    group_names = []
    for lo, hi in KEY_GROUPS:
        if lo >= i:
            continue
        hi = min(hi, i - 1)
        label = f"group{lo}-{hi}"
        for kind in ("A", "M", "AM"):
            names = [(j, l) for j in range(lo, hi + 1) for l in kind]
            key = label + kind
            group_names.append(key)
            inputs[key] = (x.float() + sum(diff[j] for j in names)).to(x)
    names = list(inputs)
    keys, values, mask = get_kv(p, i, h, ref[i])
    q = query(p, i, h, torch.stack(list(inputs.values())))
    assert torch.equal(q[0], ref[i]["q"][:, h])
    assert torch.equal(q[1], alt_rows(ref[i]["q"][:, h]))
    # Separate calls for stable single-step precision.
    z = torch.stack(
        [
            F.scaled_dot_product_attention(
                arm[:, None, None, :].contiguous(),
                keys[:, None],
                values[:, None],
                attn_mask=mask,
                scale=128**-0.5,
            )[:, 0, 0]
            for arm in q
        ]
    )
    assert torch.equal(z[0], ref[i]["head"][:, h])

    def align(t):
        d = t.float() - t[:1].float()
        return ((d * d[1]).sum((1, 2)) / d[1].square().sum().clamp_min(1e-10)).tolist()

    zs, qs = align(z), align(q)
    projection = {name: dict(head=zz, query=qq) for name, zz, qq in zip(names, zs, qs)}
    values_to_measure = ["self", "query"]
    if specific is None:
        for kind in ("head", "query"):
            candidates = [k for k in names if "." in k and not k.endswith(".A")]
            ordered = sorted(
                candidates, key=lambda k: abs(projection[k][kind]), reverse=True
            )
            values_to_measure += ordered[:take]
        values_to_measure += group_names
    else:
        values_to_measure += [k for k in specific if k in inputs]
    values_to_measure = list(dict.fromkeys(values_to_measure))
    report = {}
    for start in range(0, len(values_to_measure), 18):
        batch = values_to_measure[start : start + 18]
        m = ref[i]["head"][None].repeat(len(batch), 1, 1, 1)
        m[:, :, h, :] = z[[names.index(k) for k in batch]]
        results = from_heads(p, ref, i, m)
        if start == 0:
            assert torch.equal(results[0], p.original)
        for k, r in zip(batch, results):
            report[k] = contrast(p, r, p.original, "swap")
    return dict(
        receive=f"{i}.{h}",
        read_q_rows=[128 * h, 128 * (h + 1)],
        projections=projection,
        via_query=report,
        tokens=tokens(p, keys, q[:2], mask),
    )


@torch.inference_mode()
def trace(model, tag, receivers=RECEIVERS, from_source=None):
    t0 = time.perf_counter()
    p = Replay(model, tag)
    ref = states(tag)
    diff = senders(p, ref, max(i for i, h in receivers))
    results = dict(tag=tag, n=p.n, receivers={})
    for i, h in receivers:
        name = f"{i}.{h}"
        keys = from_source["receivers"][name]["via_query"] if from_source else None
        r = one(p, ref, diff, (i, h), specific=keys)
        results["receivers"][name] = r
        ranking = sorted(
            [
                (round(v["fixed"][0], 2), k)
                for k, v in r["via_query"].items()
                if "." in k
            ],
            key=lambda t: -abs(t[0]),
        )
        print(
            tag,
            name,
            "time",
            round(time.perf_counter() - t0, 1),
            "via q",
            round(r["via_query"]["query"]["fixed"][0], 2),
            ranking[:5],
            [(k["token"], round(k["mass"][2], 2)) for k in r["tokens"][:4]],
            flush=True,
        )
        save(OUT / f"edges-{tag}.json", results)
    return results


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    model = model_at()
    source = None
    for tag in args.tags:
        r = trace(model, tag, from_source=source)
        if source is None:
            source = r
