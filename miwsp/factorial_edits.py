"""Compare arm A, B and A+B in an identical full-position GPU prefill.

Use measured outcomes for each arm and verify exact factor concatenation.
The two main effects and the interaction for the fixed task are descriptive.
No least-squares analysis or estimates from a trained predictor.
"""

from itertools import product
from argparse import ArgumentParser
import hashlib, json
from .common import OUT, WORK, save, torch, digest
from .weights import read
from .staging import compare
from .suffix_screen import requests


def contrast(v, y):
    assert v.shape == (4, len(y), 2)
    hit = v[:, :, 1].eq(151657)
    yes = hit == y[None, :]
    opening = v[:, :, 0]
    interaction = opening[3] - opening[2] - opening[1] + opening[0]
    cells = {}
    for w in product((False, True), repeat=4):
        n = int(yes.eq(torch.tensor(w)[:, None]).all(0).sum())
        if n:
            cells["".join(str(int(b)) for b in w)] = n
    assert sum(cells.values()) == len(y)
    result = dict(
        n=len(y),
        count=yes.sum(1).tolist(),
        correct_in_each_arm=cells,
        first_corrected=((~yes[0]) & yes[1]).sum().item(),
        second_corrected=((~yes[0]) & yes[2]).sum().item(),
        first_broken=(yes[0] & (~yes[1])).sum().item(),
        second_broken=(yes[0] & (~yes[2])).sum().item(),
        net_interaction=int(
            (yes[0].int() + yes[3].int() - yes[1].int() - yes[2].int()).sum()
        ),
    )
    for label, j in [
        ("all", torch.ones_like(y)),
        ("supported", y),
        ("unsupported", ~y),
    ]:
        if not j.any():
            continue
        margin = opening[:, j]
        t = interaction[j]
        result[label] = dict(
            n=int(j.sum()),
            mean_margin=margin.mean(1).tolist(),
            mean_suppression=(margin[0] - margin).mean(1).tolist(),
            mean_interaction=float(t.mean()),
            mean_abs_interaction=float(t.abs().mean()),
            peak=float(t.abs().max()),
            switches=(hit[:, j] != hit[0, j]).sum(1).tolist(),
            braces=v[:, j, 1].eq(4913).sum(1).tolist(),
        )
    return result


def table(scope, names):
    first, second, joint = [read(WORK / "plans" / k) for k in names]
    compare(joint, first + second)
    assert not {p.target for p in first} & {p.target for p in second}
    path = OUT / f"suffix-cuda-{scope}.json"
    r = json.loads(path.read_text())
    result = dict(
        arms=["base"] + names,
        source_sha=digest(path),
        identical_factors=True,
        panels={},
        trace={},
    )
    totals, go = [], []
    for panel, d in r.items():
        _, ids, positive, target = requests(panel)
        trace = hashlib.sha256(
            json.dumps([ids, positive.tolist(), target]).encode()
        ).hexdigest()
        assert target == 151657 and trace == d["inputs_sha256"]
        for k in names:
            assert d["arms"][k]["recipe"] == digest(WORK / "plans" / k / "recipe.json")
        y = positive[d["order"]]
        x = torch.tensor([d["actual"][k] for k in result["arms"]])
        item = contrast(x, y)
        assert item["count"] == [d["scores"][k]["all"]["ok"] for k in result["arms"]]
        result["panels"][panel] = item
        result["trace"][panel] = trace
        if panel in ("fit", "paraphrase", "available", "binding"):
            totals.append(x)
            go.append(y)
    if totals:
        result["panels"]["core"] = contrast(torch.cat(totals, dim=1), torch.cat(go))
    return result


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--scope", default="agreement")
    p.add_argument(
        "--arms", nargs=3, default=["stage-fine16", "stage-strong", "stage-cohesive"]
    )
    a = p.parse_args()
    d = table(a.scope, a.arms)
    save(OUT / f"factorial-{a.scope}-{a.arms[-1]}.json", d)
    for k, v in d["panels"].items():
        print(k, v["count"], v["net_interaction"], v["correct_in_each_arm"], flush=True)
