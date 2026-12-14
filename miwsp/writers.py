"""Trace two physical MLP reads back to their residual-stream writers.

Decompose a signed scalar before interchange experiments. Ranking uses
construction cases only. Matrix products reconstruct half-precision hidden
states approximately. Log a separate remainder from every rounded stage.
"""

from .common import model_at, save, OUT, torch
from .logic import POLARITY, ALL, TEST
from .directions import stored
from .round8 import quiet, read, compile_ops
from .product_paths import output_axes
from .weights import variant

I = 17


def build(m):
    k = read(I, 512, "both", "guard")
    return compile_ops(
        m, I, k, output_axes(m, I)["h18_11"] * 4, "round8i17b512bguardx4"
    )


def physical(m):
    x = m.model.layers[I].mlp
    i, j = quiet(I)
    k = read(I, 512, "both", "guard")
    g, e, n = k
    up = x.up_proj.weight[i].float()
    assert torch.equal(up, x.up_proj.weight[j].float())
    scale = (up.norm() / e.norm()).log2().round().exp2()
    G = x.gate_proj.weight[[i, j]].float()
    return torch.stack([up / scale, (G[0] - G[1]) / 12, -G.mean(0) / 6])


def collect(m, tags, mode):
    # Divide by the true RMS of each example. Decomposition is before
    # rounding the normalized vector and the three scalar output products.
    b = m.model.layers[I]
    k = physical(m)
    gamma = b.post_attention_layernorm.weight.float()
    d = k * gamma[None]
    a = [stored(t) for t in tags]

    def concat(j, key):
        return torch.cat([v[j][key] for v in a]).float()

    h = concat(I, "mid")
    resp = concat(I, "ln2") @ k.T
    scale = (h.square().mean(1) + b.post_attention_layernorm.variance_epsilon).rsqrt()
    rows = len(h)
    # Position order is domain, requested literal, then action yes/no.
    assert rows == 384
    polarity = torch.tensor(POLARITY).repeat_interleave(rows // 8)
    role = torch.tensor([1.0, -1.0]).repeat(rows // 2)
    eq = polarity * role
    goals = torch.stack([eq, polarity, torch.ones_like(eq)], 1)
    total = (h @ d.T) * scale[:, None]
    parts = {"embedding": concat(0, "pre") @ d.T * scale[:, None]}
    layers = {}
    channels = {}

    def score(x):
        return (x * goals).mean(0)

    for j in range(I + 1):
        layer = m.model.layers[j]
        o = layer.self_attn.o_proj.weight.float()
        v = concat(j, "head")
        w = (d @ o).reshape(3, 16, 128)
        activ = torch.einsum("bhd,ahd->bha", v, w)
        activ *= scale[:, None, None]
        for r in range(16):
            parts[f"{j}.{r}"] = activ[:, r]
        check = score(activ.sum(1))
        att = concat(j, "att") @ d.T * scale[:, None]
        goal = {"att": score(att).tolist(), "att_from_heads": check.tolist()}
        if j < I:
            A = layer.mlp.down_proj.weight.float()
            z = concat(j, "z")
            head = d @ A
            mid = z @ head.T * scale[:, None]
            pred = concat(j, "mlp") @ d.T * scale[:, None]
            parts[f"{j}.M"] = mid
            goal["mlp"] = score(pred).tolist()
            goal["mlp_from_cells"] = score(mid).tolist()
            # One scalar per input axis and physical down column.
            channels[j] = (head * ((goals * scale[:, None]).T @ z) / rows).T
        layers[j] = goal
    out = {}
    summed = sum(parts.values())
    for idx, key in enumerate(("E", "P", "guard")):
        ranked = {k: float(score(v)[idx]) for k, v in parts.items()}
        heads = sorted(
            [(n, x) for n, x in ranked.items() if "." in n and not n.endswith(".M")],
            key=lambda a: a[1],
            reverse=True,
        )
        blocks = sorted(
            [(n, x) for n, x in ranked.items() if n.endswith(".M")],
            key=lambda a: a[1],
            reverse=True,
        )
        cells = torch.stack([t[:, idx] for t in channels.values()]).flatten()
        order = cells.argsort(descending=True)
        table = [
            (int(t) // 6144, int(t) % 6144, float(cells[t]))
            for t in torch.cat([order[:16], order[-16:]])
        ]
        out[key] = dict(
            heads=heads,
            blocks=blocks,
            cells=table,
            embed=ranked["embedding"],
            predicted=float(score(resp)[idx]),
            full_precision=float(score(total)[idx]),
            from_parts=float(score(summed)[idx]),
            max_abs_error=float((resp - summed)[:, idx].abs().max()),
            scale_std=float(scale.std()),
        )
        print(
            mode,
            key,
            "total",
            round(out[key]["predicted"], 3),
            "sum",
            round(out[key]["from_parts"], 3),
            "head",
            [(k, round(v, 3)) for k, v in heads[:5] + heads[-2:]],
            "MLPs",
            [(k, round(v, 3)) for k, v in blocks[:4]],
            flush=True,
        )
    return dict(order=tags, reads=out, layers=layers)


@torch.inference_mode()
def main():
    m = model_at()
    ops = build(m)
    with variant(m, ops):
        for tags, mode in ((ALL, "source"), (TEST, "dev")):
            data = collect(m, tags, mode)
            save(OUT / f"writers-{mode}.json", data)


if __name__ == "__main__":
    main()
