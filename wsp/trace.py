"""Read-only inspection of contributions at the next-token decision."""

import argparse
import json
from collections import Counter
import numpy as np
import torch
from .probe import BASE, CALL_ID, EVIDENCE, WORK, load_model, formatter, batches, positions
from .synthetic import series
from .external import split

SEEDS = [1741, 1949, 2309]


def trace_cases():
    return list(series(0, SEEDS[0])) + list(series(12, SEEDS[1])) + split()[0]


@torch.inference_mode()
def capture(model, tok, cases, batch_size=12):
    handler = formatter()
    store = {}
    idx = []
    hooks = []

    def save(name, tensor):
        value = tensor.detach().cpu()
        if name not in store:
            store[name] = torch.empty((len(cases), *value.shape[1:]), dtype=value.dtype)
        store[name][idx] = value

    # Slice before copying. Keep GPU work to a single readback per activation kind.
    acts = {}
    for j, block in enumerate(model.model.layers):
        for key, module in [
            ("attn", block.self_attn.o_proj),
            ("mid", block.post_attention_layernorm),
            ("z", block.mlp.down_proj),
        ]:
            hooks.append(
                module.register_forward_pre_hook(
                    lambda m, x, k=key, i=j: acts.__setitem__((k, i), x[0][:, -1].clone())
                )
            )
        hooks.append(
            block.register_forward_hook(
                lambda m, x, y, i=j: acts.__setitem__(("res", i), y[:, -1].clone())
            )
        )
    try:
        for step, (idx, x) in enumerate(batches(cases, handler, tok, batch=batch_size)):
            logits = (
                model(**x, position_ids=positions(x), logits_to_keep=1, use_cache=False)
                .logits[:, 0]
                .float()
            )
            for k in ("attn", "mid", "z", "res"):
                save(k, torch.stack([acts[(k, i)] for i in range(len(model.model.layers))], dim=1))
            save("tokens", x.attention_mask.sum(-1))
            save("last", x.input_ids[:, -1])
            save("score", logits[:, CALL_ID])
            save("first", logits.argmax(dim=-1))
            logits[:, CALL_ID] = -torch.inf
            alt_s, alt = logits.topk(8, dim=-1)
            save("alternatives", alt)
            save("alt_logits", alt_s)
            if step % 20 == 0:
                print("trace", step, len(cases), flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    store["margin"] = store["score"] - store["alt_logits"][:, 0]
    store["embedding"] = model.model.embed_tokens.weight[store["last"]].cpu()
    store["unembed"] = model.lm_head.weight[CALL_ID].cpu()
    store["gamma"] = model.model.norm.weight.cpu()
    store["uid"] = [c.uid for c in cases]
    store["group"] = [c.group for c in cases]
    store["positive"] = torch.tensor([bool(c.calls) for c in cases])
    return store


def rows(data, groups, part=None):
    idx = torch.tensor([g in groups for g in data["group"]])
    if part is not None:
        idx &= torch.tensor(
            [int(u[:2]) // 12 == part if not u.startswith("x") else False for u in data["uid"]]
        )
    return idx


def lens(d, model):
    res = d["res"].float()
    mid = d["mid"].float()
    prev = torch.cat([d["embedding"].float()[:, None], res[:, :-1]], dim=1)
    alt = model.lm_head.weight[d["alternatives"][:, 0]].cpu().float()
    delta = (d["unembed"].float() - alt) * d["gamma"].float()
    delta /= torch.sqrt(res[:, -1].square().mean(-1) + 1e-6)[:, None]
    gains = {}
    for label, act in (("attention", mid - prev), ("mlp", res - mid), ("sum", res)):
        gains[label] = torch.einsum("bld,bd->bl", act, delta)
    return gains


def stats(d, model, tok):
    gains = lens(d, model)
    table = {}
    for k in sorted(set(d["group"])):
        ix = rows(d, [k])
        margin = d["margin"][ix].numpy()
        n = int(ix.sum())
        table[k] = dict(
            n=n,
            start=int((d["first"][ix] == CALL_ID).sum()),
            margins=np.round(np.percentile(margin, [10, 25, 50, 75, 90]), 3).tolist(),
            mean=float(margin.mean()),
            alternatives=Counter(tok.decode(int(i)) for i in d["alternatives"][ix, 0]).most_common(
                5
            ),
            rms=float(d["res"][ix, -1].float().square().mean(-1).sqrt().mean()),
            **{key: v[ix].mean(0).tolist() for key, v in gains.items()},
        )
    return table


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--name", default="base")
    ap.add_argument("--checkpoint", type=type(BASE), default=BASE)
    args = ap.parse_args()
    cases = trace_cases()
    model, tok = load_model(args.checkpoint)
    trace = capture(model, tok, cases)
    torch.save(trace, WORK / f"trace-{args.name}.pt")
    summary = stats(trace, model, tok)
    (EVIDENCE / f"trace-{args.name}.json").write_text(json.dumps(summary, indent=2) + "\n")
    for k, v in summary.items():
        print(k, v["n"], v["start"], v["margins"], round(v["rms"], 2), v["alternatives"])
