"""Interchange two computed factors and trace the paths after a real program.

At the receiver after attention in block 17, observe the two post-BF16
gate preactivations. Half the difference isolates polarity and half the
sum isolates their common offset. The up value is the equality signal.
Using a recipient's own two coefficients exactly reconstructs its gates.
"""

from .common import torch, model_at, OUT, save
from .logic import TEST, POLARITY
from .round8 import plans, quiet
from .directions import stored
from .replay import Replay
from .weights import variant
from .screen import summary

I = 17


def factors(model):
    z = {}
    c = quiet(I)
    b = model.model.layers[I].mlp
    for tag in TEST:
        a = stored(tag)[I]["ln2"]
        g = b.gate_proj(a)[:, c].float()
        u = b.up_proj(a)[:, c].float()
        assert torch.equal(u[:, 0], u[:, 1])
        h = g.mean(-1)
        p = (g[:, 0] - g[:, 1]) / 2
        assert torch.equal(g, torch.stack([h + p, h - p], 1))
        z[tag] = torch.stack([u[:, 0], p, h], -1)
    return z


def one(p, s, data, k):
    c = quiet(I)
    base = data[p.tag]
    other = data[TEST[k ^ 1]]
    assert POLARITY[k] != POLARITY[k ^ 1]
    n = len(base)
    j = torch.arange(n)
    prefix = s[I]["pre"][None]
    ix = (j + 4) % n
    # Within each family the order is requested-value, then action role.
    # Across the opposite clause swap the action role to preserve both literals.
    opp = other[j ^ 1]
    toggled = base[j ^ 1]
    moved = base[ix]
    arms = {"base": base, "edited": base, "zero": base * 0}
    for label, donor in [
        ("flip_result", toggled),
        ("flip_clause", opp),
        ("family", moved),
        ("both", other),
        ("flip_request", base[j ^ 3]),
    ]:
        for axis, dims in (
            ("E", [0]),
            ("P", [1]),
            ("G", [2]),
            ("EP", [0, 1]),
            ("EPG", [0, 1, 2]),
        ):
            m = base.clone()
            m[:, dims] = donor[:, dims]
            arms[label + "_" + axis] = m
    for key in (
        "positive_branch",
        "negative_branch",
        "zero_E",
        "zero_P",
        "zero_G",
        "block18.11",
        "block19M",
        "block21.12",
        "block21.13",
        "block24.6",
        "block27M",
        "blockLate",
        "allowLateAtt",
        "allowLateMLP",
    ):
        arms[key] = base.clone()
    for k1, k2 in enumerate("EPG"):
        arms["zero_" + k2][:, k1] = 0
    names = list(arms)
    a = torch.stack(list(arms.values()))

    def change(i, key, x):
        if i == I:
            if key == "gate":
                h = a[:, :, 2]
                w = a[:, :, 1]
                y = x.clone()
                y[:, :, c] = torch.stack([h + w, h - w], -1).to(y)
                assert torch.equal(y[1], x[1])
                return y
            if key == "up":
                y = x.clone()
                y[:, :, c] = a[:, :, :1].to(y)
                assert torch.equal(y[1], x[1])
                return y
            if key == "z":
                x = x.clone()
                x[names.index("positive_branch"), :, c[1]] = 0
                x[names.index("negative_branch"), :, c[0]] = 0
            if key == "mlp":
                x = x.clone()
                x[0] = s[I]["mlp"]
            return x
        if key not in ("head", "mlp"):
            return x
        y = x.clone()
        y[names.index("blockLate")] = s[i][key]
        if key == "head":
            y[names.index("allowLateMLP")] = s[i][key]
            for layer, h in [(18, 11), (21, 12), (21, 13), (24, 6)]:
                if layer == i:
                    y[names.index(f"block{i}.{h}"), :, h] = s[i][key][:, h]
        else:
            y[names.index("allowLateAtt")] = s[i][key]
            if i in (19, 27):
                y[names.index(f"block{i}M")] = s[i][key]
        return y

    actual = p.run(start=I, x=prefix)
    logits = p.run(change, start=I, x=prefix.expand(len(arms), -1, -1))
    assert torch.equal(logits[0], p.reference)
    assert torch.equal(logits[1], actual[0])
    assert torch.equal(logits[2], logits[names.index("zero_E")])
    report = {key: summary(v, p.original) for key, v in zip(names, p.stats(logits))}
    return dict(
        arms=report,
        read=base.tolist(),
        edited_logits_equal=True,
        baseline_logits_equal=True,
    )


@torch.inference_mode()
def main():
    m = model_at()
    name = "round8i17b512bguardx4"
    program = plans(m)[name]
    with variant(m, program):
        data = factors(m)
        out = {}
        for k, tag in enumerate(TEST):
            p = Replay(m, tag)
            z = one(p, stored(tag), data, k)
            out[tag] = z
            print(
                tag,
                *[
                    z["arms"][j]["ok"]
                    for j in (
                        "base",
                        "edited",
                        "flip_result_E",
                        "flip_result_P",
                        "flip_clause_E",
                        "flip_clause_P",
                        "both_EP",
                        "family_EP",
                    )
                ],
                flush=True,
            )
            save(OUT / "ep-test.json", dict(program=name, report=out))


if __name__ == "__main__":
    main()
