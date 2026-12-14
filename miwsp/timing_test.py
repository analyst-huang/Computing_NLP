"""A causal comparison of an earlier L16 controller and a late single-cell edit.

All arms share each case's original prefix, including its own first call.
The only item moved between different cases in the new program is the input
to a specific gate or up row. The old program's tests stay within a case.
"""

import json
from .common import torch, OUT, save, model_at
from .replay import Replay, alt_rows
from .scan import states, cell_edit
from .screen import summary
from .weights import variant
from .directions import DEVS
from .broad import plans
from .relocate import location


def comparison(p, z):
    vals = p.stats(z)
    return [summary(v, p.original) for v in vals]


def early(model, p, s):
    rank = json.loads((OUT / "mlp-scope-source-0.json").read_text())["rank"]
    top = [v["channel"] for v in rank[:16]]
    rng = torch.Generator().manual_seed(906)
    control = torch.randperm(6144, generator=rng)[:16].tolist()
    with cell_edit(model):
        d, z = p.capture()
    assert all(torch.equal(s[k]["post"], d[k]["post"]) for k in range(16))
    sources = {
        "one": {21: [5]},
        "late": {24: [2]},
        "core": {21: [5], 22: [3], 24: [2]},
        "heads": {18: [0], 21: [5], 22: [3], 24: [2]},
        "twins": {18: [1], 21: [4], 22: [2], 24: [3]},
        "counter": {17: [7], 19: [7], 24: [7]},
        "control": {18: [7], 21: [9], 22: [0], 24: [11]},
    }
    last = {
        "scope1": top[:1],
        "scope16": top,
        "random16": control,
        "native102": [102],
        "suppress": [r["channel"] for r in rank[-16:]],
    }
    arms = [("self", ""), ("early", "")]
    arms.extend(
        (kind, pos)
        for pos in [*sources, *last, "final", "every_att", "every_mlp", "everything"]
        for kind in ("inject", "block")
    )

    def change(i, k, x):
        if k not in ("head", "mlp", "z"):
            return x
        y = x.clone()
        for j, (kind, pos) in enumerate(arms[2:], 2):
            donor = d if kind == "inject" else s
            if pos in sources and i in sources[pos] and k == "head":
                ids = sources[pos][i]
                y[j, :, ids] = donor[i][k][:, ids]
            if i == 27 and k == "z" and pos in last:
                ids = last[pos]
                y[j, :, ids] = donor[i][k][:, ids]
            if i == 27 and pos == "final" and k == "mlp":
                y[j] = donor[i][k]
            if (pos in ("every_att", "everything") and k == "head") or (
                pos in ("every_mlp", "everything") and k == "mlp"
            ):
                y[j] = donor[i][k]
        return y

    x = torch.stack(
        [(s if kind in ("self", "inject") else d)[17]["pre"] for kind, pos in arms]
    )
    logits = p.run(change, start=17, x=x)
    assert torch.equal(logits[0], p.reference)
    assert torch.equal(logits[1], z)
    return {"_".join(a).strip("_"): v for a, v in zip(arms, comparison(p, logits))}


def late(model, p, s, program):
    J = location()
    arms = [
        "self",
        "late",
        "swap_gate",
        "swap_up",
        "swap_both",
        "zero_gate",
        "zero_up",
        "reverse_up",
        "previous_gate",
        "previous_up",
    ]
    arms.extend(["other_gate", "other_switch"])

    def transform(i, k, t):
        if k not in ("gate", "up"):
            return t
        y = t.clone()
        a = t[1, :, J]
        for j, key in enumerate(arms):
            if key in ("swap_" + k, "swap_both"):
                y[j, :, J] = alt_rows(a)
            if key == "zero_" + k:
                y[j, :, J] = 0
            if key == "reverse_up" and k == "up":
                y[j, :, J] = -a
            if key == "previous_" + k:
                y[j, :, J] = s[27][k][:, J]
            if k == "gate" and key.startswith("other_"):
                donor = torch.roll(a, 2)
                y[j, :, J] = donor if key == "other_gate" else alt_rows(donor)
        return y

    x = s[27]["pre"][None].expand(len(arms), -1, -1)
    with variant(model, program):
        logits = p.run(transform, start=27, x=x)
        direct = p.run(start=27, x=x[:1])
        assert torch.equal(logits[1], direct[0])
        assert torch.equal(
            logits[arms.index("zero_gate")], logits[arms.index("zero_up")]
        )
    logits[0] = p.reference
    return {a: v for a, v in zip(arms, comparison(p, logits))}


@torch.inference_mode()
def main():
    m = model_at()
    names = ["round6weakb512g2s24", "round6weakb128g4s32", "round6allb128g4s32"]
    prog = plans(m)
    report = {}
    for tag in [*DEVS[4:], "order-dev-1"]:
        p = Replay(m, tag)
        s = states(tag)
        r = {"early": early(m, p, s)}
        for name in names:
            r[name] = late(m, p, s, prog[name])
        report[tag] = r
        print(
            tag,
            "original",
            r["early"]["self"]["ok"],
            "earlier",
            r["early"]["early"]["ok"],
            "later",
            [r[k]["late"]["ok"] for k in names],
            flush=True,
        )
        save(OUT / "timing-test.json", report)


if __name__ == "__main__":
    main()
