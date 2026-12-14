"""Factorial interactions in actual cached counterfactuals.

Use exactly two or three switches. Higher-order terms are defined by
finite differences from each endpoint. Positive denotes the donor-signed
direction. Inspect both the average and typical magnitude. No linear
approximation. Treat immediate end as an independent binary outcome.
"""

import json
from .common import OUT, save, torch
from .echo_turn import END


def derivatives(v):
    # subset order uses low-order bit as first factor
    assert len(v) > 1 and not len(v) & (len(v) - 1)
    z = v.clone()
    bit = 1
    while bit < len(v):
        for i in range(len(v)):
            if i & bit:
                z[i] -= z[i ^ bit]
        bit *= 2
    for i in range(len(v)):
        assert torch.allclose(
            sum(z[j] for j in range(len(v)) if j & i == j), v[i], rtol=0, atol=1e-7
        )
    return z


def summary(v):
    assert v.ndim == 1
    return dict(
        mean=float(v.mean()),
        mean_abs=float(v.abs().mean()),
        rms=float(v.square().mean().sqrt()),
        both=float(v.abs().max()),
        positive=int((v > 0).sum()),
        negative=int((v < 0).sum()),
        zero=int((v == 0).sum()),
    )


def compare(x, labels):
    assert len(x) == 1 << len(labels)
    names = [
        "+".join(k for i, k in enumerate(labels) if j & (1 << i)) for j in range(len(x))
    ]
    k = derivatives(x)
    report = {a: summary(t) for a, t in zip(names[1:], k[1:])}
    total = x[-1] - x[0]
    report["net"] = summary(total)
    report["net_minus_single"] = summary(
        total - sum(k[1 << i] for i in range(len(labels)))
    )
    margins = {}
    for i, key in enumerate(labels):
        a = x[1 << i] - x[0]
        b = x[-1] - x[(len(x) - 1) ^ (1 << i)]
        margins[key] = dict(
            first=summary(a),
            last=summary(b),
            opposite=int((a * b < 0).sum()),
            only_first=int(((a != 0) & (b == 0)).sum()),
            only_last=int(((a == 0) & (b != 0)).sum()),
        )
    return dict(mobius=report, marginal=margins)


def rows():
    desc = json.loads((OUT / "echo-carriers.json").read_text())
    values = {}
    for group in ("layers", "factors"):
        content = [
            json.loads((OUT / (p + ".json")).read_text())["actual"]
            for p in desc[group]["sources"]
        ]
        for k in content[0]:
            v = torch.cat([torch.tensor(p[k]).double() for p in content])
            if k in values:
                assert torch.equal(v, values[k])
            values[k] = v
    return values


def main():
    z = rows()
    assert torch.equal(z["recover_keys"], z["values"])
    assert torch.equal(z["recover_values"], z["keys"])
    table = {}
    for label, k, n in [
        ("kv", ["own", "keys", "values", "partner"], ["K", "V"]),
        (
            "groups",
            [
                "own",
                "v18_full",
                "v19_full",
                "joint_full",
                "recover_joint_full",
                "recover_v19_full",
                "recover_v18_full",
                "partner",
            ],
            ["V18.6", "V19.0", "rest"],
        ),
    ]:
        x = torch.stack([z[t] for t in k])
        sign = 1.0 - (torch.arange(x.size(1)) % 2).double() * 2
        assert len(sign) == 384
        metrics = {
            "margin": x[:, :, 0],
            "read": x[:, :, 2],
            "end": (x[:, :, 1] == END).double(),
        }
        out = {}
        for key, v in metrics.items():
            out[key] = {}
            for way, y in [("forward", v * sign), ("reverse", -v.flip(0) * sign)]:
                out[key][way] = t = compare(y, n)
                print(
                    label,
                    key,
                    way,
                    [
                        (k, round(w["mean"], 3), round(w["mean_abs"], 3))
                        for k, w in t["mobius"].items()
                    ],
                )
        table[label] = dict(names=k, bits=n, results=out)
    save(OUT / "echo-interaction.json", table)


if __name__ == "__main__":
    main()
