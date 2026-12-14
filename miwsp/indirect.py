"""Test the indirect path from head 17.1 via MLPs to a layer-19 program.

Rank channels by their counterbalanced, frozen-normalization contribution
on construction services. Test selection, complements and restoration on
other services. Intercept the *actual* output of each intermediate MLP
after a head intervention, then reinsert only that edge to the two new
units, holding the rest of the second pass at the recipient state.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import torch, model_at, OUT, save
from .read_link import sites, gate_row, pairs
from .free import program
from .weights import variant
from .initial import ELIG, MORE, ELIG_DEV, OTHER
from .directions import stored
from .replay import Replay, alt_rows


def rank(m, d):
    data = [stored(tag) for tag in ELIG + MORE]

    def values(j, k):
        return torch.cat([s[j][k] for s in data]).float()

    b = m.model.layers[19]
    scale = (
        values(19, "mid").square().mean(1) + b.post_attention_layernorm.variance_epsilon
    ).rsqrt()
    table = {}
    for i in (16, 17, 18):
        z = values(i, "z") * scale[:, None]
        diff = (z[1::2] - z[::2]).mean(0)
        col = m.model.layers[i].mlp.down_proj.weight.float().T @ d
        effect = col * diff
        top = effect.argsort(descending=True)
        observed = (values(i, "mlp") @ d) * scale
        score = float((observed[1::2] - observed[::2]).mean())
        units = [
            dict(
                channel=int(j),
                response=float(diff[j]),
                coefficient=float(col[j]),
                effect=float(effect[j]),
            )
            for j in torch.cat([top[:128], top[-16:]])
        ]
        table[i] = dict(
            actual=score,
            computed=float(effect.sum()),
            top=units,
            positive=float(effect.clip(min=0).sum()),
            negative=float(effect.clip(max=0).sum()),
            cum={n: float(effect[top[:n]].sum()) for n in (1, 4, 16, 64, 128)},
        )
    return table


def natural(p, s):
    effects = {}

    def route(i, k, x):
        if i == 17 and k == "head":
            x = x.clone()
            x[0, :, 1] = alt_rows(x[0, :, 1])
        if (i, k) in (
            (17, "att"),
            (17, "mlp"),
            (18, "att"),
            (18, "mlp"),
            (19, "att"),
            (19, "mid"),
            (18, "z"),
        ):
            effects[i, k] = x[0]
        return x

    logits = p.run(route, start=17, x=s[17]["pre"][None])
    obs = p.stats(logits)[0]
    return effects, obs


def component(b, s, rows, donor, part="z"):
    original = s[18]
    t = original[part].clone()
    t[:, rows] = donor[:, rows]
    if part == "gate":
        t = b.mlp.act_fn(t) * original["up"]
    if part == "up":
        t = b.mlp.act_fn(original["gate"]) * t
    return b.mlp.down_proj(t)


def raw_variants(p, s, ranked):
    b = p.model.model.layers[18]
    ref = s[19]["mid"]
    altered, direct = natural(p, s)
    delta = {(i, k): v.float() - s[i][k].float() for (i, k), v in altered.items()}
    ds = delta[17, "att"]

    def insert(x):
        return (ref.float() + x).to(ref)

    def pair(i, key):
        return alt_rows(s[i][key]).float() - s[i][key].float()

    def diff(z):
        return z.float() - s[18]["mlp"].float()

    assert torch.equal(b.mlp(b.post_attention_layernorm(s[18]["mid"])), s[18]["mlp"])
    # Strict 17.1 -> MLP 18 -> edited cells route. The only difference
    # visible to MLP 18 is the change at the sender's rounded W_O output.
    induced = b.mlp(b.post_attention_layernorm((s[18]["mid"].float() + ds).to(ref)))
    m17, m18 = delta[17, "mlp"], delta[18, "mlp"]
    al = altered[19, "mid"]
    records = {
        "identity": ref,
        "swap": alt_rows(ref),
        "head": insert(ds),
        "18_strict": insert(diff(induced)),
        "17_cascade": insert(m17),
        "18_cascade": insert(m18),
        "17_18_cascade": insert(m17 + m18),
        "head_MLPs": insert(ds + m17 + m18),
        "other_attention": insert(delta[18, "att"] + delta[19, "att"]),
        "entire_cascade": al,
        "skip_18": (al.float() - m18).to(ref),
        "skip_MLPs": (al.float() - m18 - m17).to(ref),
        "18_pair": insert(pair(18, "mlp")),
        "17_pair": insert(pair(17, "mlp")),
        "17_18_pair": insert(pair(17, "mlp") + pair(18, "mlp")),
    }
    for n in (1, 4, 16, 64, 128):
        subset = ranked[:n]
        for route, donor in (
            ("pair", alt_rows(s[18]["z"])),
            ("head", altered[18, "z"]),
        ):
            c = component(b, s, subset, donor)
            records[f"{route}_top{n}"] = insert(diff(c))
            if n in (16, 64):
                other = torch.tensor([j for j in range(6144) if j not in subset])
                records[f"{route}_rest{n}"] = insert(
                    diff(component(b, s, other, donor))
                )
    for name, subset in (
        ("opposite", ranked[-16:]),
        ("adjacent", ranked[16:32]),
        ("positive", ranked[:16]),
    ):
        for k in ("gate", "up", "z"):
            z = component(b, s, subset, alt_rows(s[18][k]), k)
            records[f"{name}_{k}"] = insert(diff(z))
    return records, direct, altered


def assay(p, s, c, ranked):
    m = p.model
    b = m.model.layers[19]
    r, head_all, obs = raw_variants(p, s, ranked)
    base = p.run(start=19, x=s[19]["pre"][None])
    original = p.stats(base)[0]
    names = list(r)
    h = b.post_attention_layernorm(torch.stack(list(r.values())))
    gv = b.mlp.gate_proj(h)[:, :, c]
    uv = b.mlp.up_proj(h)[:, :, c]
    metrics = {}
    for start in range(0, len(r), 10):
        sub = names[start : start + 10]

        def update(i, k, x):
            if i == 19 and k in ("gate", "up"):
                x = x.clone()
                t = gv if k == "gate" else uv
                x[:, :, c] = t[start : start + len(sub)]
            return x

        logits = p.run(update, start=19, x=s[19]["pre"][None].expand(len(sub), -1, -1))
        if start == 0:
            assert torch.equal(logits[0], base[0])
        for j, (name, data) in enumerate(zip(sub, p.stats(logits))):
            item = pairs(data, p.original, original, p)
            g = gv[start + j].float().mean(-1)
            item["gap"] = float((g[1::2] - g[::2]).mean())
            metrics[name] = item
    # Now re-run the full 17.1 intervention. Keep all downstream
    # effects except for a selected, counterfactual restoration in MLP18.
    rows = [
        ("full", None),
        ("recover_1", ranked[:1]),
        ("recover_16", ranked[:16]),
        ("recover_64", ranked[:64]),
        ("recover_128", ranked[:128]),
        ("recover_18", None),
        ("recover_17", None),
        ("recover_both", None),
        ("recover_head", None),
        ("restore_read", None),
    ]

    def restore(i, k, x):
        if i == 17 and k == "head":
            x = x.clone()
            x[:, :, 1] = alt_rows(x[0, :, 1].clone())[None]
            x[-2, :, 1] = s[17]["head"][:, 1]
        if i == 18 and k == "z":
            x = x.clone()
            for j, (_, subset) in enumerate(rows):
                if subset is not None:
                    x[j, :, subset] = s[i]["z"][:, subset]
        if i in (17, 18) and k == "mlp":
            x = x.clone()
            x[5 if i == 18 else 6] = s[i]["mlp"]
            x[7] = s[i]["mlp"]
        if i == 19 and k in ("up", "gate"):
            x = x.clone()
            x[-1, :, c] = (uv if k == "up" else gv)[0]
        return x

    logits = p.run(restore, start=17, x=s[17]["pre"][None].expand(len(rows), -1, -1))
    assert torch.equal(logits[-2], base[0])
    assert torch.equal(p.stats(logits)[0], head_all)
    natural_path = {
        k: pairs(y, p.original, original, p) for (k, _), y in zip(rows, p.stats(logits))
    }
    return dict(to_rows=metrics, unrestricted=natural_path)


def main():
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    m = model_at()
    for name in a.names:
        ops = program(m, name)
        i, c = sites(ops)
        assert i == 19
        t = perf_counter()
        with variant(m, ops):
            d = gate_row(m, i, c)
            scores = rank(m, d)
            ranked = [item["channel"] for item in scores[18]["top"]]
            log = dict(name=name, rank=scores, panels={})
            print(name, ranked[:7], scores[18]["cum"], flush=True)
            for tag in ELIG_DEV + OTHER:
                p = Replay(m, tag)
                data = assay(p, stored(tag), c, ranked)
                log["panels"][tag] = data
                save(OUT / ("indirect-" + name + ".json"), log)
                print(
                    tag,
                    round(perf_counter() - t, 1),
                    [
                        data["to_rows"][k]["ok"]
                        for k in (
                            "identity",
                            "head",
                            "18_strict",
                            "18_cascade",
                            "entire_cascade",
                            "18_pair",
                            "pair_top16",
                            "swap",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    main()
