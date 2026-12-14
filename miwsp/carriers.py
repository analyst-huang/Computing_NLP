"""A three-step direct path from a prefix write through V to the final decision.

Rank senders on the construction set only, along the value contrast. An
activation swap can remain silent even on this path. Preserve the negative
evidence and the reverse interventions.
"""

from argparse import ArgumentParser
from functools import lru_cache
import time
from .common import OUT, torch, save, model_at
from .directions import mean_difference
from .scan import states, contrast
from .prefix import prefix_file
from .replay import Replay, alt_rows
from .values import prefill, att, from_heads


@lru_cache(maxsize=12)
def writes(tag, pos):
    d = torch.load(prefix_file(tag), weights_only=True, mmap=True)
    assert d["tag"] == tag
    k = d["points"].index(pos)
    return {r: x[:, k] for r, x in d["states"].items()}


def values(layer, x):
    return layer.self_attn.v_proj(layer.input_layernorm(x)).reshape(len(x), 8, 128)


def centers(v):
    a = mean_difference(v)
    return a / a.norm().clamp_min(1e-12)


def axis(model, tag, i, h, pos):
    assert "source" in tag
    x = writes(tag, pos)[i, "pre"]
    return centers(values(model.model.layers[i], x)[:, h // 2].float())


def piece(x):
    return float((x[::2] - x[1::2]).mean())


def direct(model, tag, i, h, pos, u):
    """Additive decomposition along B=V.T @ u before rounding."""
    d = writes(tag, pos)
    layers = model.model.layers
    x = d[i, "pre"].float()
    layer = layers[i]
    a = layer.input_layernorm
    b = layer.self_attn.v_proj.weight[128 * (h // 2) : 128 * (h // 2 + 1)].float()
    k = (u @ b) * a.weight.float()
    denom = (x.square().mean(-1) + a.variance_epsilon).rsqrt()
    y = values(layer, d[i, "pre"])[:, h // 2].float() @ u
    cells = {}
    total = (d[0, "pre"].float() @ k) * denom
    start = piece(total)
    for j in range(i):
        proj = (k @ layers[j].self_attn.o_proj.weight.float()).view(16, 128)
        terms = (d[j, "head"].float() * proj).sum(2) * denom[:, None]
        for t in range(16):
            cells[(j, t)] = piece(terms[:, t])
        mlp = (d[j, "mlp"].float() @ k) * denom
        cells[(j, -1)] = piece(mlp)
        total = total + terms.sum(1) + mlp
    order = sorted(cells, key=lambda item: -cells[item])
    return dict(
        observed=piece(y),
        rebuilt=piece(total),
        start=start,
        max_abs=float((total - y).abs().max()),
        writers=[(j, t, cells[j, t]) for j, t in order],
    )


def choices(rank, i):
    heads = [(j, t) for j, t, r in rank["writers"] if t >= 0]
    ff = [(j, t) for j, t, r in rank["writers"] if t < 0]
    ops = {
        "self": [],
        "one": heads[:1],
        "sibling": [(heads[0][0], heads[0][1] ^ 1)],
        "five": heads[:5],
        "mates": [(j, h ^ 1) for j, h in heads[:5]],
        "two_mlp": ff[:2],
        "top": heads[:10] + ff[:2],
        "allpositive": [(j, t) for j, t, r in rank["writers"] if r > 0],
        "allnegative": [(j, t) for j, t, r in rank["writers"] if r < 0],
        "other": [x for x in heads + ff if x not in heads[:10] + ff[:2]],
        "all_heads": heads,
        "all_mlp": ff,
        "all": heads + ff,
    }
    return ops


def replay_writes(model, d, i, ops):
    """Only changed sender writes enter the V read at the designated token."""
    layers = model.model.layers
    x = d[0, "pre"]
    assert torch.equal(x, alt_rows(x))
    x = x[None].expand(len(ops), -1, -1)
    for j in range(i):
        att = d[j, "head"][None].expand(len(ops), -1, -1, -1).clone()
        mlp = d[j, "mlp"][None].expand(len(ops), -1, -1).clone()
        for r, entries in enumerate(ops.values()):
            sl = [t for lay, t in entries if lay == j and t >= 0]
            if sl:
                att[r, :, sl] = alt_rows(d[j, "head"][:, sl])
            if (j, -1) in entries:
                mlp[r] = alt_rows(d[j, "mlp"])
        x = x + layers[j].self_attn.o_proj(att.flatten(2)) + mlp
    assert torch.equal(x[0], d[i, "pre"])
    assert torch.equal(x[-1], alt_rows(x[0]))
    block = layers[i]
    y = block.self_attn.v_proj(block.input_layernorm(x)).reshape(
        len(ops), len(x[0]), 8, 128
    )
    assert torch.equal(y[-1], alt_rows(y[0]))
    return y


@torch.inference_mode()
def destination(model, p, s, source, i, h, pos):
    u = axis(model, source, i, h, pos)
    ranking = direct(model, source, i, h, pos, u)
    dev = direct(model, p.tag, i, h, pos, u)
    ops = choices(ranking, i)
    y = replay_writes(model, writes(p.tag, pos), i, ops)
    original = y[0, :, h // 2].float()
    change = alt_rows(original) - original
    line = ((change @ u)[:, None]) * u[None]
    swap = {k: a[:, h // 2] for k, a in zip(ops, y)}
    swap.update(
        projection=(original + line).bfloat16(),
        perpendicular=(original + change - line).bfloat16(),
        axis_midpoint=(original + line * 0.5).bfloat16(),
    )
    # Replace the distinct component with the mean of each pair.
    # This last condition clamps every value coordinate, including off-axis.
    q, k, v, mask = prefill(p, s, i)
    assert torch.equal(y[0], v[:, :, pos])
    swap["midpoint"] = (original + change * 0.5).bfloat16()
    partner = original.roll(4, dims=0)
    # A cross-family donor with the same role and position in the design.
    swap["same_role"] = partner.bfloat16()
    arms = {"original": s[i]["head"]}
    shifts = {}
    for name, val in swap.items():
        V = v.clone()
        V[:, h // 2, pos] = val
        a = att(q, k, V, mask)
        shifts[name] = piece((original - val.float()) @ u)
        out = s[i]["head"].clone()
        out[:, h] = a[:, h]
        arms[name] = out
        if name in ("one", "top", "all", "projection"):
            arms[name + "_both"] = a
            mate = s[i]["head"].clone()
            mate[:, h ^ 1] = a[:, h ^ 1]
            arms[name + "_mate"] = mate
    observed = {}
    names = list(arms)
    for t in range(0, len(names), 12):
        ks = names[t : t + 12]
        r = from_heads(p, s, i, torch.stack([arms[k] for k in ks]))
        for key, a in zip(ks, r):
            if key in ("original", "self"):
                assert torch.equal(a, p.original)
            observed[key] = contrast(p, a, p.original, "swap")
    return dict(
        source=source,
        tag=p.tag,
        i=i,
        h=h,
        pos=pos,
        weight_rows=[128 * (h // 2), 128 * (h // 2 + 1)],
        ranking=ranking,
        held=dev,
        sets=ops,
        shift=shifts,
        effects=observed,
    )


def routes(tag):
    if tag.startswith("fit-"):
        return "fit-source-0", [(15, 9, -8), (17, 1, -5), (17, 14, -5)]
    return "if-source-0", [(17, 1, -11), (18, 15, -11), (19, 6, -5)]


def main():
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    m = model_at()
    for tag in args.tags:
        p = Replay(m, tag)
        s = states(tag)
        anchor, loc = routes(tag)
        rows = {}
        t = time.perf_counter()
        for i, h, pos in loc:
            r = destination(m, p, s, anchor, i, h, pos)
            rows[f"{i}.{h}"] = r
            print(
                tag,
                i,
                h,
                pos,
                round(time.perf_counter() - t, 1),
                r["sets"]["one"][0],
                {
                    k: round(r["effects"][k]["fixed"][0], 2)
                    for k in (
                        "one",
                        "top",
                        "all",
                        "projection",
                        "perpendicular",
                        "same_role",
                    )
                },
                flush=True,
            )
            save(OUT / f"carriers-{tag}.json", rows)


if __name__ == "__main__":
    main()
