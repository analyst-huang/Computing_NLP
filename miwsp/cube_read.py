"""Separate semantic factors without training a probe or reading any BFCL data.

On a balanced 2 x 2 x 2 cube, changes of sign form an orthogonal basis.
Every coefficient is a mean difference, defined before inspecting responses.
"""

from argparse import ArgumentParser
from collections import defaultdict
from .common import torch, model_at, OUT, WORK, cache, points, save
from .replay import Replay, run_check
from .directions import stored
from .factorial import validate


def tags(split):
    return tuple(f"cube-{split}-{k}" for k in range(4))


def labels(n):
    t = torch.arange(n)
    assert n % 8 == 0
    E = 1 - 2 * ((t >> 1) & 1).float()
    D = 1 - 2 * (t & 1).float()
    P = D * E
    L = 1 - 2 * ((t >> 2) & 1).float()
    V = E * L
    factors = {
        "mean": torch.ones_like(E),
        "E": E,
        "P": P,
        "D": D,
        "request": L,
        "observed": V,
        "request_cue": L * P,
        "observed_cue": P * V,
    }
    x = torch.stack(list(factors.values()))
    assert torch.equal(x @ x.T, n * torch.eye(8))
    return factors


def axes(x):
    z = x.reshape(len(x), -1).float()
    return {tag: signs @ z / len(z) for tag, signs in labels(len(x)).items()}


def separation(values):
    out = {}
    for k, t in labels(len(values)).items():
        if k == "mean":
            continue
        x = values[t == 1, None] - values[t < 0][None]
        out[k] = dict(
            auc=float((x.gt(0).float() + 0.5 * x.eq(0)).mean()), gap=float(x.mean())
        )
    return out


def local(x, basis):
    z = x.reshape(len(x), -1).float()
    return {
        key: dict(
            norm=float(v.norm()),
            attributes=separation(z @ (v / v.norm().clamp_min(1e-8))),
        )
        for key, v in basis.items()
        if key != "mean"
    }


def assemble(model, tag):
    cs, ids, _ = points(tag)
    validate(cs, ids)
    cache(tag, model)
    if not (WORK / "states" / (tag + ".pt")).exists():
        run_check(model, tag)
    return tag


def features(tag):
    s = stored(tag)
    for i in (3, 7, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27):
        yield f"ln2_{i}", s[i]["ln2"]
        for h in ((2,) if i == 3 else (1, 4, 9, 11, 12, 13, 14, 15)):
            yield f"head_{i}_{h}", s[i]["head"][:, h]


def assess():
    source = tags("source")
    factors = defaultdict(dict)
    for tag in source:
        for key, x in features(tag):
            factors[key][tag] = axes(x)
    all_scores = {}
    for j, tag in enumerate(tags("dev")):
        records = {}
        for key, x in features(tag):
            views = {}
            f = factors[key]
            for mode, which in {
                "other": [s for s in source if s != source[j]],
                "matched": [source[j]],
                "first": source[:1],
            }.items():
                basis = {
                    axis: torch.stack([f[t][axis] for t in which]).mean(0)
                    for axis in f[source[0]]
                }
                views[mode] = local(x, basis)
            records[key] = views
        all_scores[tag] = records
        save(OUT / "cube-read.json", all_scores)
        print(
            tag,
            [
                (
                    i,
                    *[
                        round(
                            records[f"ln2_{i}"]["other"][k]["attributes"][k]["auc"], 3
                        )
                        for k in ("E", "P", "D")
                    ],
                )
                for i in (13, 17, 19, 21, 27)
            ],
            flush=True,
        )


def run_one(m, tag):
    p = Replay(m, tag)
    real = p.original
    z = labels(p.n)
    scores = axes(real[:, 0:1])
    result = dict(
        n=p.n,
        fixed={k: v.item() for k, v in scores.items()},
        correct=int((real[:, 2].eq(p.target)).sum()),
        call={k: [int(real[v == t, 2].sum()) for t in (1, -1)] for k, v in z.items()},
        paired=separation(real[:, 0]),
    )
    for k in ("E", "P"):
        result["conditional_" + k] = {}
        for role in (1, -1):
            mask = z[k] == role
            result["conditional_" + k][role] = dict(
                n=int(mask.sum()), ok=int((real[mask, 2] == p.target[mask]).sum())
            )
    return result


def main():
    ap = ArgumentParser()
    ap.add_argument("--only", nargs="+")
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    m = model_at()
    groups = a.only or [
        tag for pair in zip(tags("source"), tags("dev")) for tag in pair
    ]
    if not a.summarize:
        for tag in groups:
            assemble(m, tag)
        if a.only:
            return
    result = {k: run_one(m, k) for k in groups}
    save(OUT / "cube-native.json", result)
    assess()


if __name__ == "__main__":
    main()
