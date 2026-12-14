"""Inspect token decisions, attention routing, and per-head logit contributions.

All hooks are read-only and confined to diagnostics. Attention summaries use
the same Q/K projections and RoPE, with FP32 softmax for the inspected rows.
"""

import json
import argparse
from .probe import WORK, EVIDENCE, CALL_ID, load_model, torch
from .anchors import batches, panel_frames


@torch.inference_mode()
def inspect(model, data, tokenizer, measure_attention=False, capture_layers=()):
    from transformers.models.qwen3.modeling_qwen3 import rotate_half

    hooks = []
    results = []
    pre = {}
    record = {}

    def save(k, v):
        record[k] = v.cpu()

    def routing(module, args, kwargs, layer):
        # Qwen uses pre-rotation per-head RMSNorm. Grouped KV serves pairs of heads.
        h = kwargs["hidden_states"]
        b, width, dim = h.shape
        head_dim = module.head_dim
        q = module.q_norm(module.q_proj(h[bi, ti]).view(len(bi), -1, head_dim))
        k = module.k_norm(module.k_proj(h).view(b, width, -1, head_dim))
        co, si = kwargs["position_embeddings"]
        q = q * co[bi, ti, None, :] + rotate_half(q) * si[bi, ti, None, :]
        k = k * co[:, :, None, :] + rotate_half(k) * si[:, :, None, :]
        # Avoid quadratically sized maps, gathering only the diagnostic queries.
        heads = q.shape[1]
        nkv = k.shape[2]
        chunks = []
        for start in range(0, len(bi), max(8, min(64, 50000 // width))):
            s = slice(start, start + max(8, min(64, 50000 // width)))
            a = (
                torch.einsum(
                    "nhgd,nthd->nhgt", q[s].reshape(-1, nkv, heads // nkv, head_dim), k[bi[s]]
                )
                .reshape(-1, heads, width)
                .float()
                * module.scaling
            )
            a.masked_fill_(~valid[s, None, :], -torch.inf)
            mass = a.softmax(-1)
            chunks.append(mass @ region_masks[s])
        pre[layer, "route"] = torch.cat(chunks)

    for j, block in enumerate(model.model.layers):
        if measure_attention:
            hooks.append(
                block.self_attn.register_forward_pre_hook(
                    lambda m, a, kw, i=j: routing(m, a, kw, i), with_kwargs=True
                )
            )
            hooks.append(
                block.self_attn.o_proj.register_forward_pre_hook(
                    lambda m, x, i=j: pre.__setitem__((i, "out"), x[0][bi, ti])
                )
            )
        if j in capture_layers:
            for k, module in [("mid", block.post_attention_layernorm), ("z", block.mlp.down_proj)]:
                hooks.append(
                    module.register_forward_pre_hook(
                        lambda m, x, key=k, i=j: pre.__setitem__((i, key), x[0][bi, ti])
                    )
                )
            hooks.append(
                block.register_forward_hook(
                    lambda m, x, y, i=j: pre.__setitem__((i, "res"), y[bi, ti])
                )
            )
    if measure_attention:
        hooks.append(
            model.model.norm.register_forward_pre_hook(
                lambda m, x: pre.__setitem__("final", x[0][bi, ti])
            )
        )

    try:
        for itr, (x, events, regions) in enumerate(batches(data, tokenizer.pad_token_id)):
            record = {}
            bi, ti, target, uids, groups, roles = zip(*events)
            bi, ti, target = [torch.tensor(y, device="cuda") for y in [bi, ti, target]]
            wanted = torch.where(target < 0, CALL_ID, target)
            if measure_attention:
                valid = x.attention_mask[bi].bool() & (
                    torch.arange(regions.shape[1], device="cuda")[None, :] <= ti[:, None]
                )
                same = x.input_ids[bi] == wanted[:, None]
                region_masks = torch.stack(
                    [regions[bi] == k for k in (1, 2, 3)]
                    + [same & (regions[bi] == k) for k in (1, 2)],
                    dim=-1,
                ).float()
            h = model.model(**x, use_cache=False).last_hidden_state[bi, ti]
            logits = model.lm_head(h).float()
            rows = torch.arange(len(events), device="cuda")
            pred = logits.argmax(-1)
            score = logits[rows, wanted]
            logits[rows, wanted] = -torch.inf
            alt_score, alt = logits.max(dim=-1)
            margin = score - alt_score
            save("target", target)
            save("pred", pred)
            save("alt", alt)
            save("margin", torch.where(target < 0, -margin, margin))
            save("correct", torch.where(target < 0, pred.ne(CALL_ID), pred.eq(target)))
            record.update(uid=list(uids), group=list(groups), role=list(roles))
            if measure_attention:
                rms = (pre["final"].float().square().mean(-1) + 1e-6).sqrt()
                d = (model.lm_head.weight[wanted] - model.lm_head.weight[alt]).float()
                d *= torch.where(target.lt(0), -1.0, 1.0)[:, None]
                d *= model.model.norm.weight.float()[None, :] / rms[:, None]
                contribution = []
                for j, layer in enumerate(model.model.layers):
                    W = layer.self_attn.o_proj.weight
                    val = (d @ W.float()) * pre[j, "out"].float()
                    contribution.append(val.view(len(events), 16, 128).sum(-1))
                save("direct", torch.stack(contribution, 1))
                save(
                    "route",
                    torch.stack([pre[j, "route"] for j in range(len(model.model.layers))], 1),
                )
            for j in capture_layers:
                for key in ("mid", "z", "res"):
                    save(f"{key}{j}", pre[j, key])
            pre.clear()
            results.append(record)
            if itr % 32 == 0 and (capture_layers or measure_attention):
                print("diagnostic batch", itr, flush=True)
    finally:
        for h in hooks:
            h.remove()
    return {
        key: (
            torch.cat([r[key] for r in results])
            if torch.is_tensor(results[0][key])
            else sum([r[key] for r in results], [])
        )
        for key in results[0]
    }


def mask(d, role=None, group=None):
    def check(q, value):
        return q is None or (value == q if isinstance(q, str) else value in q)

    return torch.tensor([check(role, r) and check(group, g) for r, g in zip(d["role"], d["group"])])


def summarize(d):
    result = {}
    for r in sorted(set(d["role"])):
        ix = mask(d, r)
        ok = d["correct"][ix]
        m = d["margin"][ix]
        t = {
            "n": len(ok),
            "good": int(ok.sum()),
            "mean": round(m.mean().item(), 4),
            "p10": round(m.quantile(0.10).item(), 4),
            "p50": round(m.median().item(), 4),
        }
        if "route" in d:
            t["direct"] = d["direct"][ix].mean(0).tolist()
            t["mass"] = d["route"][ix].mean(0).tolist()
        result[r] = t
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("dataset", nargs="+")
    ap.add_argument("--attention", action="store_true")
    ap.add_argument("--layers", type=int, nargs="*", default=[27])
    args = ap.parse_args()
    model, tok = load_model()
    for name in args.dataset:
        data = panel_frames(name, tok)
        d = inspect(model, data, tok, args.attention, args.layers)
        torch.save(d, WORK / f"scope-{name}.pt")
        table = summarize(d)
        (EVIDENCE / f"scope-{name}.json").write_text(
            json.dumps(table, separators=(",", ":")) + "\n"
        )
        for k, v in table.items():
            print(name, k, v["good"], v["n"], v["mean"], v["p10"])
