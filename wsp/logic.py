"""SwiGLU site × evidence gates for openings and argument boundaries."""

import json
import math
from .neurons import normalized, original, project
from .scope import mask
from .context import centroids
from .probe import WORK, EVIDENCE, torch


def select_native(layer, indices):
    a, b, w = [original(layer, "mlp." + p + "_proj").float() for p in ("gate", "up", "down")]
    ranked = (a.norm(dim=1) * b.norm(dim=1) * w.norm(dim=0)).argsort()
    return [int(i) for i in ranked[:indices]]


def unit(core, optional, slots, gamma, kind, j):
    hc, ho, hs = [normalized(d, j, gamma) for d in (core, optional, slots)]
    group = centroids(core)

    def read(d, z, roles, key=None):
        return z[mask(d, roles, key)].mean(0)

    if kind == "open":
        events = ("start", "abstain")
        target = hc[group["mismatch"]].mean(0)
        anchors = [hc[group[g]].mean(0) for g in ("yes", "follow", "next", "finished", "chat")]
        anchors += [read(optional, ho, "start"), read(slots, hs, "start")]
        res = core[f"res{j}"].float()
        write = res[group["mismatch"]].mean(0) - res[group["yes"]].mean(0)
    elif kind == "close":
        events = ("close", "comma")
        target = hc[group["omit"]].mean(0)
        anchors = [
            hc[group["keep"]].mean(0),
            read(optional, ho, "endname"),
            read(core, hc, "endname"),
            read(slots, hs, "comma"),
        ]
        res = core[f"res{j}"].float()
        write = res[group["omit"]].mean(0) - res[group["keep"]].mean(0)
    elif kind == "empty":
        events = ("empty", "nonempty")
        target = read(optional, ho, "empty")
        anchors = [
            read(d, z, event)
            for d, z in [(core, hc), (optional, ho), (slots, hs)]
            for event in ("nonempty",)
        ]
        res = optional[f"res{j}"].float()
        write = read(optional, res, "empty") - read(optional, res, "nonempty")
    else:
        raise ValueError(kind)
    data = [(d, z, mask(d, events)) for d, z in [(core, hc), (optional, ho), (slots, hs)]]
    on = torch.cat([z[ix] for d, z, ix in data]).mean(0)
    off = torch.cat([z[~ix] for d, z, ix in data]).mean(0)
    g = 6 * project(on, [off]) - 8 * project(off, [on])
    u = project(target, anchors + [off])
    w = write / torch.nn.functional.silu(torch.tensor(6.0))
    factor = 2 ** round(math.log2(float(w.norm() / u.norm())) / 2)
    return {"gate": g, "up": u * factor, "down": w / factor}


def stats(data, j, gamma, vectors):
    h = normalized(data, j, gamma)

    def response(key):
        return (h @ vectors[key].bfloat16().float()).bfloat16()

    rate = (torch.nn.functional.silu(response("gate")) * response("up")).float()
    norms = rate * vectors["down"].norm() / data[f"res{j}"].float().norm(dim=1)
    result = {}
    for label in sorted(set(data["role"])):
        ix = mask(data, label)
        z = norms[ix]
        result[label] = dict(
            n=int(ix.sum()),
            mean=float(z.mean()),
            sd=float(z.std(unbiased=False)),
            abs_mean=float(z.abs().mean()),
            max_abs=float(z.abs().max()),
        )
    return result


def main():
    def load(name):
        return torch.load(WORK / f"scope-{name}.pt", map_location="cpu", weights_only=True)

    d, e, s, sv, ev = map(
        load,
        ("syntax_design", "syntax_empty_design", "slot_design", "slot_dev", "syntax_empty_dev"),
    )
    bank = torch.load(WORK / "neurons.pt", map_location="cpu", weights_only=True)
    proposals, reports = {}, {}
    for j, kind, which in [(16, "open", 1), (20, "close", 1), (20, "empty", 2)]:
        # Reserve the smallest unit for the earlier stopping experiment.
        index = select_native(j, 3)[which]
        gamma = original(j, "post_attention_layernorm")
        vectors = unit(d, e, s, gamma, kind, j)
        plans = []
        for part, v in vectors.items():
            name = f"logic_{kind}_{part}.{j}"
            bank[name] = v, torch.ones(1)
            plans.append(
                dict(
                    op="replace",
                    layer=j,
                    matrix=part,
                    column=index,
                    name=name,
                    scale=0.5 if part == "down" else 1.0,
                )
            )
        proposals["logic_" + kind] = plans
        reports[kind] = dict(
            index=index,
            norms={p: float(v.norm()) for p, v in vectors.items()},
            slot_dev=stats(sv, j, gamma, vectors),
            empty_dev=stats(ev, j, gamma, vectors),
        )
        print(
            kind,
            index,
            " ".join(
                r + "=%.3f/%.3f" % (q["mean"], q["max_abs"])
                for r, q in reports[kind]["slot_dev"].items()
            ),
        )
    proposals["logic_args"] = proposals["logic_close"] + proposals["logic_empty"]
    proposals["logic_three"] = proposals["logic_open"] + proposals["logic_args"]
    proposals["logic_mute"] = [
        dict(s, scale=0.0) for s in proposals["logic_three"] if s["matrix"] == "down"
    ]
    torch.save(bank, WORK / "logic.pt")
    (EVIDENCE / "plan-logic.json").write_text(json.dumps(proposals, indent=2) + "\n")
    (EVIDENCE / "logic-features.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
