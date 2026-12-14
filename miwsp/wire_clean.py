"""Test physical removal of specific incoming nuisance directions.

The 4 up rows are the only change from stage-steady. Compute a group of
incoming columns from construction data only. For a whole attention head,
zero the direct 17.2-normalized projection of its service-dependent shifts,
not all 128 channels. Contrast with suppressing a small set of individual
W_down output directions. Selection is always on the old comparison axis.
"""

from functools import lru_cache
from .common import OUT, torch, save, model_at
from .recenter import source, options, respecify, score
from .neutralize import terms
from .geometry import spectrum, conditional
from .offset_writers import I, physical, compute, indices, sum_rows
from .offset_incoming import path, projections


@lru_cache(maxsize=1)
def source_only(m):
    x, idx, y, checks, emb = compute(m, "source", physical(m)[0])
    selection = {
        k: [idx[t][j] for j in ids.tolist()]
        for k, (t, ids) in indices(x, y).items()
        if "_layer" not in k
    }
    return selection


def inputs(m, key, selection):
    assert key in ("source", "wrapper")
    data = torch.load(path(key), weights_only=True, mmap=True)
    ln = m.model.layers[I].post_attention_layernorm
    w = ln.weight.float()
    inv = (data["mid"].float().square().mean(1) + ln.variance_epsilon).rsqrt()
    modules = dict(projections(m))

    def direct(group):
        total = 0.0
        for layer, index in selection[group]:
            name = group[0] + str(layer)
            sl = (
                slice(index * 128, (index + 1) * 128)
                if name[0] == "a"
                else slice(index, index + 1)
            )
            z = data[name][:, sl].float()
            weight = modules[name].weight[:, sl].float()
            total = total + z @ weight.T
        return sum_rows(total * (inv[:, None] * w), "mean")

    return direct


def remove(means):
    out = []
    for sub in means.chunk(2):
        out.extend(list(sub[:-1] - sub.mean(0)))
    return out


def make_guards(m):
    pick = source_only(m)
    mods = dict(projections(m))
    gain = m.model.layers[I].post_attention_layernorm.weight.float()
    result = {}
    for key, name in [
        ("high", "d_offset_top64"),
        ("rand", "d_random64"),
        ("lv", "d_agreement_top64"),
        ("short", "d_offset_top16"),
    ]:
        result[key] = [
            gain * mods["d" + str(l)].weight[:, j].float() for l, j in pick[name]
        ]
    for s, word in [("source", ""), ("wrapper", "api")]:
        read = inputs(m, s, pick)
        for k, v in [
            ("single", "a_offset_top1"),
            ("heads", "a_offset_top4"),
            ("coin", "a_random4"),
            ("four", "a_agreement_top4"),
            ("sixteen", "a_offset_top16"),
            ("cells", "d_offset_top64"),
        ]:
            result[word + k] = remove(read(v))
    result["both"] = result["high"] + result["heads"]
    result["cross"] = result["heads"] + result["apiheads"]
    result["crosshigh"] = result["cross"] + result["high"]
    result["crosscoin"] = result["coin"] + result["apicoin"]
    result["combined"] = result["cells"] + result["heads"]
    return result


@lru_cache(maxsize=1)
def choices(m):
    directions = make_guards(m)
    result = {"steady": options()["steady"]}
    d, base, p = source()
    ordinary = [x for k in ("mean", "P", "L", "V", "F") for x in remove(p[k])]
    api = list(terms("wrapper")["mean"])
    for label, g in [("raw", []), ("flat", ordinary), ("api", ordinary + api)]:
        for key, v in directions.items():
            guard = base + g + v
            t = conditional(d, guard, spectrum(I), "soft512")
            assert (torch.stack(guard) @ t).abs().max() < 1e-3 and (
                d @ t - 1
            ).abs() < 1e-3
            result["wire" + label + key] = t
    return result


@lru_cache(maxsize=1)
def plans(m):
    return respecify(m, choices(m))


if __name__ == "__main__":
    m = model_at()
    x = choices(m)
    table = score(x)
    save(OUT / "wire-source-ranking.json", source_only(m))
    save(OUT / "wire-screen.json", table)
    for k, r in table.items():
        x = r["eq-dev"]
        print(
            k,
            x["wrong"],
            round(x["power"]["mean"]["square"], 3),
            round(x["mu"], 2),
            *[
                (r[t]["right"], r[t]["wrong"])
                for t in ("role-dev", "shift-dev", "if_dev")
            ],
            r["xdev"]["active"],
            r["extra"]["active"],
            round(r["norm"], 3),
            flush=True
        )
