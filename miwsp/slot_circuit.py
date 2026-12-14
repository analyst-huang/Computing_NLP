"""Which block-21 writes turn a desired operation into a token to copy?

Transplant a last-position residual just before vs just after block 21.
Use a donor who sees the two labels exchanged, the recipient positioned
cache, and donor K/V only for the last (current) token. On this trajectory
transplant individual heads, complements, K, V, and source positions.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import model_at, OUT, torch, save
from .opaque import MOVES, metric, positions
from .opaque_study import collect, brief
from .replay import untouched
from .values import prefill
from .routing import att


def role_mask(width, n, info, which):
    a = torch.zeros(n, width, dtype=torch.bool)
    for row in info:
        i = row["at"]
        for pos in row["positions"][which]:
            a[i : i + 8, pos] = True
    assert a.sum(1).unique().numel() == 1
    return a[:, None, :, None]


def variants(p, s, i, info, mode, full):
    q, k, v, mask = prefill(p, s, i)
    j = torch.arange(p.n) ^ MOVES[mode]
    assert torch.equal(mask, mask[j])
    alt_q = q[j]

    def current(z):
        y = z.clone()
        y[:, :, -1] = z[j, :, -1]
        return y

    K, V = current(k), current(v)
    donor = s[i]["head"][j]
    normal = att(alt_q, K, V, mask)
    assert torch.equal(att(alt_q, k[j], v[j], mask), donor)
    ys = {"before": normal, "after": donor, "anchor": s[i]["head"]}
    for h in range(16):
        for name, base, incoming in (
            ("only", normal, donor),
            ("except", donor, normal),
        ):
            z = base.clone()
            z[:, h] = incoming[:, h]
            ys[name + str(h)] = z

    # In these arms all heads see the same values or keys. Only
    # include the current token from donor in the other half.
    def choice(key, ks, vs):
        y = att(alt_q, ks, vs, mask)
        ys[key] = y
        for h in (0, 1):
            u = normal.clone()
            u[:, h] = y[:, h]
            ys[key + "_h" + str(h)] = u

    choice("keys", k[j], V)
    choice("values", K, v[j])
    if full:
        for name in ("names", "descriptions", "query"):
            idx = role_mask(k.size(2), p.n, info, name)
            choice("V_" + name, K, torch.where(idx, v[j], V))
            choice("K_" + name, torch.where(idx, k[j], K), V)
            choice("other_V_" + name, K, torch.where(idx, V, v[j]))
            choice("KV_" + name, torch.where(idx, k[j], K), torch.where(idx, v[j], V))
        for a in (0, 1):
            keep = torch.zeros_like(mask).transpose(-1, -2)
            for start, m in enumerate(info):
                keep[8 * start : 8 * start + 8, :, m["positions"]["names"][a], :] = True
            choice("value_slot" + str(a), K, torch.where(keep, v[j], V))
    return ys


def logits(p, s, i, arms, idx, actual):
    b = p.layers[i]
    metrics = {}
    rows = list(arms)
    start = s[i]["pre"][idx]
    ref = p.run(start=i, x=start[None])
    target = p.run(start=i + 1, x=s[i]["post"][idx][None])
    for k in range(0, len(rows), 6):
        group = rows[k : k + 6]
        x = torch.stack([arms[name] for name in group]).flatten(2)
        mid = start[None] + b.self_attn.o_proj(x)
        after = mid + p.feed(i, mid, untouched)
        y = p.run(start=i + 1, x=after)
        if not k:
            assert torch.equal(ref[0], y[0])
            assert torch.equal(target[0], y[1])
            assert torch.equal(after[1], s[i]["post"][idx])
        obs = metric(y, p.want, p.other)
        for name, r in zip(group, obs):
            metrics[name] = brief(p, r)
            actual[name] = r.tolist()
    f = metrics["before"]["mean"]
    for z in metrics.values():
        z["from_before"] = z["mean"] - f
    return metrics


def assay(p, s, info, i, mode, full=False):
    t = {}
    idx = torch.arange(p.n) ^ MOVES[mode]
    arms = variants(p, s, i, info, mode, full)
    measures = logits(p, s, i, arms, idx, t)
    return dict(layer=i, mode=mode, full_identity=True, arm=measures, raw=t)


@torch.inference_mode()
def main():
    p = ArgumentParser()
    p.add_argument("split", choices=["source", "dev"])
    p.add_argument("--layer", type=int, default=21)
    p.add_argument(
        "--modes", nargs="+", default=["names", "query", "descriptions", "order"]
    )
    a = p.parse_args()
    m = model_at()
    t = perf_counter()
    for k in (0, 1):
        tag = f"opaque-{a.split}-{k}"
        q, s = collect(m, tag)
        info = positions(a.split, k)
        for mode in a.modes:
            x = assay(q, s, info, a.layer, mode, mode == "names")
            save(OUT / f"slot-{tag}-{a.layer}-{mode}.json", x)
            arm = x["arm"]
            print(
                tag,
                mode,
                [
                    (n, arm[n]["correct"], round(arm[n]["mean"], 1))
                    for n in (
                        "before",
                        "after",
                        "only0",
                        "only1",
                        "except0",
                        "except1",
                        "keys",
                        "values",
                        "V_names",
                        "other_V_names",
                    )
                    if n in arm
                ],
                round(perf_counter() - t, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
