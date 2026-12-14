"""Build an explicitly multiplicative sign comparison in two SwiGLU cells.

The readout on matched and mismatched returns changes sign. A second
direction switches the interpretation under negation. In a comparison
context, the two opposite gates implement SiLU(t) - SiLU(-t) = t.
Only synthetic means and original model parameters define the vectors.
"""

import json
import math
from .probe import Case, WORK, EVIDENCE, torch
from .defer import ATTRS
from .synthetic import BOOK, msg, prior, request, signature
from .workflows import schema
from .context import centroids, ROLES
from .neurons import normalized, original, project
from .scope import mask
from .logic import select_native
from .watch import plans as watch


def suite(label):
    start = {"prod_design": 0, "prod_dev": 12, "prod_hold": 24}[label]
    for i in range(start, start + 12):
        obj, key, stem, *_ = BOOK[i]
        prefix = obj.replace(" ", "_")
        prop, desc, _, val, alt = ATTRS[(5 * i + i // 12) % len(ATTRS)]
        ref = f"{stem}-{3*i+185}"
        read = ("lookup_", "fetch_", "read_")[i % 3] + prefix + "_" + prop
        update = ("record_", "flag_", "select_")[i % 3] + prefix
        ident = {key: dict(type="string", description=f"The {obj} ID.")}
        fetch = schema(read, f"Find the {desc} of one {obj}.", ident)
        set_flag = schema(update, f"Mark one {obj} for a future scan.", ident)
        more = [signature(start + (i + j + 1) % 12) for j in range(i % 3)]
        offered = [fetch, *more, set_flag]
        if i % 2:
            offered.reverse()
        get = request(read, **{key: ref})
        act = request(update, **{key: ref})
        for j, expected in enumerate([val, alt]):
            intro = f"Check the {desc} of {obj} {ref}. "
            choice = "mark it for a future scan"
            a = f"{obj} {ref}"
            if label == "prod_design":
                forms = [
                    (
                        intro + f"If and only if it is {expected}, {choice}.",
                        intro + f"If and only if it is not {expected}, {choice}.",
                    ),
                    (
                        intro + f"Please {choice} if it is {expected}.",
                        intro + f"Please {choice} unless it is {expected}.",
                    ),
                    (
                        f"Mark {a} for a future scan only when its {desc} is {expected}. Look it up first.",
                        f"Mark {a} for a future scan except when its {desc} is {expected}. Look it up first.",
                    ),
                ]
            elif label == "prod_dev":
                forms = [
                    (
                        intro + f"Only if the answer is {expected} should you {choice}.",
                        intro + f"Only if the answer differs from {expected} should you {choice}.",
                    ),
                    (
                        intro + f"If it's {expected}, {choice}. If not, leave it as is.",
                        intro + f"If it's {expected}, leave it as is. If not, {choice}.",
                    ),
                ]
            else:
                forms = [
                    (
                        intro
                        + f"When you find {expected}, please {choice}. Otherwise take no further action.",
                        intro
                        + f"When you find {expected}, take no further action. Otherwise please {choice}.",
                    ),
                    (
                        intro
                        + f"Any value other than {expected} means stop. If it matches, {choice}.",
                        intro + f"Only {expected} means stop. If it's something else, {choice}.",
                    ),
                ]
            for f, pair in enumerate(forms):
                for sign, text in enumerate(pair):
                    for k, actual in enumerate([val, alt]):
                        group = ("neg" if sign else "pos") + ("_same" if j == k else "_diff")
                        yield Case(
                            f"prod_{i}_{f}_{sign}_{j}_{k}",
                            group,
                            [msg(text), *prior(get, {prop: actual})],
                            offered,
                            [act] if (j == k) != bool(sign) else [],
                            obj,
                        )


def vectors(core, design, layer, separate=True):
    gamma = original(layer, "post_attention_layernorm")
    h, other = [normalized(d, layer, gamma) for d in (design, core)]
    c = centroids(core)
    res = core[f"res{layer}"].float()
    write = res[c["next"]].mean(0) - res[c["finished"]].mean(0)

    def mu(g):
        return h[mask(design, ("start", "abstain"), g)].mean(0)

    a, b, c1, d = [mu(g) for g in ("pos_same", "pos_diff", "neg_same", "neg_diff")]
    mean = (a + b + c1 + d) / 4
    polarity = (a + b - c1 - d) / 4
    equal = (a - b + c1 - d) / 4
    crossed = (a - b - c1 + d) / 4
    groups = ("yes", "follow", "next", "finished", "chat", "mismatch", "close", "comma", *ROLES)
    anchors = [other[c[g]].mean(0) for g in groups]
    p = project(polarity, [mean, equal, crossed, *anchors])
    q = project(equal, [mean, polarity, crossed, *anchors])
    background = other.mean(0)
    b = project(background, [mean, equal, polarity, crossed])
    if separate:
        # Make all major control centroids read -8 even if their locations vary.
        centre = torch.stack(anchors).mean(0)
        b = project(centre, [mean, equal, polarity, crossed, *[z - centre for z in anchors[1:]]])
    return dict(p=p, q=q, off=b, w=write)


def cell(layer, mode, vectors):
    a, b, g, w = [vectors[k] for k in ("p", "q", "off", "w")]
    if mode == "swap":
        a, b = b, a
    multiplier = 2 ** round(math.log2(float((w / 6).norm() / b.norm())) / 2)
    units = select_native(layer, 3)[1:]
    bank = {}
    specs = []
    for sign, column in zip((1, -1), units):
        for part, direction in (
            ("gate", sign * 6 * a - 8 * g),
            ("up", b * multiplier),
            ("down", sign * w / (6 * multiplier)),
        ):
            name = f"product.{mode}.{layer}.{sign}.{part}"
            bank[name] = direction, torch.ones(1)
            specs.append(
                dict(
                    op="replace",
                    matrix=part,
                    column=column,
                    layer=layer,
                    name=name,
                    scale=0.5 if part == "down" else 1.0,
                )
            )
    return bank, specs


def readouts(data, layer, v):
    x = normalized(data, layer, original(layer, "post_attention_layernorm"))
    p, q, o = [x @ v[k] for k in ("p", "q", "off")]
    silu = torch.nn.functional.silu
    values = (silu(p * 6 - o * 8) - silu(-p * 6 - o * 8)) * q / 6.0
    stats = {}
    for k in sorted(set(data["group"])):
        ix = mask(data, ("start", "abstain"), k)
        if not ix.any():
            continue
        stats[k] = dict(
            n=int(ix.sum()),
            **{
                name: round(float(y[ix].mean()), 4)
                for name, y in (
                    ("polarity", p),
                    ("match", q),
                    ("off", o),
                    ("signal", values),
                    ("abs_signal", values.abs()),
                )
            },
        )
    return stats


def make(core, design, layers):
    bank, plans, stats = {}, {}, {}
    for j in layers:
        v = vectors(core, design, j)
        stats[j] = v
        for swap in ("direct", "swap"):
            b, p = cell(j, swap, v)
            bank.update(b)
            plans[f"{swap}_{j}"] = p
    return bank, plans, stats


def main():
    def load(label):
        return torch.load(WORK / f"scope-{label}.pt", map_location="cpu", weights_only=True)

    core = load("design")
    comparison = load("prod_design")
    bank, plans, stats = make(core, comparison, [16, 20, 23])
    bank.update(torch.load(WORK / "neurons.pt", map_location="cpu", weights_only=True))
    plans["pause"] = watch()["pause"]
    plans["negative_16"] = [
        dict(op, scale=-op["scale"]) if op["matrix"] == "down" else op for op in plans["direct_16"]
    ]
    plans["mute_16"] = [dict(op, scale=0.0) for op in plans["direct_16"] if op["matrix"] == "down"]
    panels = {
        k: load(k)
        for k in ("prod_design", "prod_dev", "polarity_dev", "wait_dev", "if_dev", "design")
    }
    result = {}
    for j, v in stats.items():
        result[j] = {k: readouts(d, j, v) for k, d in panels.items()}
        for k in ("prod_dev", "polarity_dev", "wait_dev"):
            print(j, k, [(s, z["signal"]) for s, z in result[j][k].items()])
    torch.save(bank, WORK / "product.pt")
    for key, val in (("plan-product", plans), ("product-features", result)):
        (EVIDENCE / f"{key}.json").write_text(json.dumps(val, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
