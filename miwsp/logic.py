"""Read equal/not, predicate polarity and their product independently.

The literal is balanced both as a requested value and as a result. Every
phrasing is used with both result values but has a fixed polarity. Paired
ordering eliminates intercepts, cross-panel tests retain them where stated.
"""

from .common import OUT, torch, save
from .directions import COND, inputs, mean_difference

RULE = tuple(f"rule-source-{i}" for i in range(4))
ALL = COND + RULE
TEST = tuple(x.replace("source", "dev") for x in ALL)
POLARITY = (1, -1, 1, -1, 1, -1, -1, 1)
pairs = [(0, 1), (2, 3), (4, 5), (7, 6)]


def auc(x, y):
    d = x[:, None] - y[None]
    return float(((d > 0).float() + (d == 0) * 0.5).mean())


def stats(x):
    x = x.reshape(-1, 2)
    a, b = x.T
    d = a - b
    return dict(
        auc=auc(a, b),
        paired=float(((d > 0).float() + 0.5 * (d == 0)).mean()),
        separation=float(d.mean()),
        pos=float(a.mean()),
        neg=float(b.mean()),
        correct=int((a > 0).sum() + (b <= 0).sum()),
        n=len(x) * 2,
    )


def order(task, t):
    return t if task == 1 else t.view(-1, 2, 2048).flip(1).flatten(0, 1)


def study(i):
    x = inputs(i, "ln1", ALL)
    dev = inputs(i, "ln1", TEST)
    directions = torch.stack([mean_difference(u) for u in x])
    pos = torch.stack([u.mean(0) for u in x])
    comparison = {}
    for j, u in enumerate(directions):
        comparison[ALL[j]] = {k: stats((v - pos[j]) @ u) for k, v in zip(TEST, dev)}
    norms = directions.norm(dim=1)
    delta = (
        directions / norms.clamp_min(1e-12)[:, None]
    )  # zero means no direction exists
    tests = {}
    for name, selection in (
        ("prior", range(4)),
        ("new", range(4, 8)),
        ("all", range(8)),
    ):
        polarity = torch.tensor([POLARITY[k] for k in selection]).float()
        rawE = (directions[list(selection)] * polarity[:, None]).mean(0)
        rawP = (pos[list(selection)] * polarity[:, None]).mean(0)
        rawAct = directions[list(selection)].mean(0)
        center = pos[list(selection)].mean(0)
        base = {}
        truth = []
        pred = []
        for k, t, v in zip(TEST, POLARITY, dev):
            z = v - center[None]
            R = z @ rawP
            E = z @ rawE
            A = z @ rawAct
            S = R * E
            truth.append(t * torch.ones_like(R))
            pred.append(R)
            base[k] = {
                "Pcorrect": int((R * t > 0).sum()),
                "Pmean": float(R.mean()),
                "E": stats(E * t),
                "PxE": stats(S),
                "Act": stats(A),
            }
        v = torch.cat(truth)
        w = torch.cat(pred)
        tests[name] = dict(Pauc=auc(w[v > 0], w[v < 0]), panels=base)
    return dict(
        norms=norms.tolist(),
        cos=(delta @ delta.T).tolist(),
        test=tests,
        transfer=comparison,
    )


if __name__ == "__main__":
    torch.set_num_threads(3)
    data = dict(order=ALL, polarities=POLARITY, layers={})
    for i in range(28):
        data["layers"][i] = study(i)
        g = data["layers"][i]["test"]["all"]
        means = [
            round(sum(v[key]["paired"] for v in g["panels"].values()) / 8, 3)
            for key in ("E", "Act", "PxE")
        ]
        print(i, round(g["Pauc"], 3), means, flush=True)
    save(OUT / "logic.json", data)
