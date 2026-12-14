"""Which factors in the complete balanced truth table leak into each wire?

Walsh decomposition into service+wording average, spurious lower orders,
and interactions. Preserve the 16 joint assignments and the two styles.
Exploratory first-stage measurement, no optimization or fitted decoder.
"""

from itertools import combinations
from .common import OUT, torch, save
from .role import factors
from .role_router import rows
from .broad_logic import cached
from .cube_gate import activation, form


def basis():
    z = factors(16)
    labels = "LVFP"
    table = {"mean": torch.ones(16)}
    for j in range(1, 5):
        for keys in combinations(labels, j):
            table["".join(keys)] = torch.stack([z[k] for k in keys]).prod(0)
    v = torch.stack(list(table.values()))
    assert torch.equal(v @ v.T, torch.eye(16) * 16)
    assert torch.equal(table["LV"], z["E"]) and torch.equal(table["LVP"], z["D"])
    return table


def analyze(w, target):
    p = basis()
    q = torch.stack(list(p.values()))
    y = w.reshape(-1, 16)
    c = y @ q.T / 16
    assert torch.allclose(c @ q, y, atol=1e-5, rtol=1e-6)
    avg = c.mean(0)
    power = (c * c).mean(0)
    spread = (c - avg).square().mean(0)
    assert torch.isclose(power.sum(), y.square().mean(), rtol=1e-5)
    a = list(p).index(target)

    def count(t):
        z = t * p[target]
        return int((z < 0).sum()), int((z < 0.25).sum())

    drops = {}
    for j, key in enumerate(p):
        if j == a:
            continue
        diff = c[:, j, None] * q[j]
        drops[key] = dict(errors=count(y - diff)[0], low=count(y - diff)[1])
    return dict(
        n=y.numel(),
        wrong=count(y)[0],
        low=count(y)[1],
        mu=float(avg[a]),
        wrong_service_sign=int((c[:, a] < 0).sum()),
        power={
            k: dict(mean=float(x), square=float(t), variance=float(v))
            for k, x, t, v in zip(p, avg, power, spread)
        },
        drops=drops,
    )


def subspace(split, pair):
    cs, h = cached("role-" + split)
    x = h["17_ln2"].float()
    assert len(x) == 384
    z = {}
    terms = []
    for tag, (e, p, t, b) in zip(("old", "local"), pair):
        for name, key, v in (
            ("E", "LV", e),
            ("P", "P", p),
            ("width", "mean", t),
            ("veto", "mean", b),
        ):
            z[tag + "_" + name] = (key, x @ v)
        w = activation(x, {"one": form(e, p, t, b, True, 2.0)})[:, 0]
        z[tag + "_out"] = ("LVP", w)
        terms.append(w)
    z["complete"] = ("LVP", sum(terms))
    return {label: analyze(v, k) for label, (k, v) in z.items()}


def show(result):
    for k, r in result.items():
        print(
            k,
            r["wrong"],
            r["low"],
            round(r["mu"], 3),
            r["wrong_service_sign"],
            sorted(
                [(round(v["square"], 3), a) for a, v in r["power"].items()],
                reverse=True,
            )[:6],
            sorted(
                [
                    (v["wrong"] if "wrong" in v else v["errors"], a)
                    for a, v in r["drops"].items()
                ]
            )[:3],
        )


if __name__ == "__main__":
    torch.set_num_threads(4)
    table = {k: subspace(k, rows()["locals"]) for k in ("source", "dev")}
    save(OUT / "literal-interactions.json", table)
    for k, d in table.items():
        print(k)
        show(d)
