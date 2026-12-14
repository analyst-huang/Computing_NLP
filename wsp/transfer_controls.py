"""Post hoc comparison of the four frozen controls on independent transfer data.

The predeclared checkpoints, factors, decoder, data, and primary comparison
remain unchanged. No BFCL predictions, questions or scores are read.
"""

import argparse
from collections import Counter
import json

from .evaluate import LOCK
from .formats import usable
from .probe import EVIDENCE
from .probe_report import responses, compare
from .transfer_audit import compare as compare_sets, structure
from .validation import HOLD, measure

CONTROLS = ("opening", "arguments", "no_sequence", "random")
MODELS = ("base", *CONTROLS[:3], "edited", "random")


def observations(name):
    items = {}
    for ds in HOLD:
        baseline, current = responses("base", ds), responses(name, ds)
        for x, y in zip(baseline, current, strict=True):
            for k in ("uid", "group", "family", "expected"):
                assert x[k] == y[k]
            key = (ds, x["uid"])
            assert key not in items
            items[key] = dict(
                positive=bool(y["expected"]),
                exact=y["status"] == "ok",
                usable=usable(y),
                calls=y["any"],
                status=y["status"],
            )
    assert len(items) == 1904
    return items


def results(data):
    totals = Counter()
    for r in data:
        totals["n"] += 1
        totals["exact"] += r["exact"]
        totals["usable"] += r["usable"]
        totals["applicable_exact"] += r["positive"] and r["exact"]
        totals["false_calls"] += not r["positive"] and r["calls"]
        totals["missed_calls"] += r["positive"] and not r["calls"]
        totals["too_many"] += r["status"] == "too_many"
    return totals


def paired(x, y):
    assert x.keys() == y.keys()
    wins = sum(y[k] and not x[k] for k in x)
    losses = sum(x[k] and not y[k] for k in x)
    return dict(
        n=len(x),
        before=sum(x.values()),
        after=sum(y.values()),
        gains=wins,
        losses=losses,
        net=wins - losses,
    )


def summarize():
    d = {name: observations(name) for name in MODELS}
    membership, domains, sizes = structure()
    records = {}
    pairs = {}
    outcomes = {}
    for name, table in d.items():
        assert table.keys() == d["base"].keys()
        matches = {k: (d["base"][k]["usable"], r["usable"]) for k, r in table.items()}
        counts = compare_sets(matches, membership, domains, sizes)
        path = EVIDENCE / f"effect-hold-{name}.json"
        workflow = json.loads(path.read_text())
        strict = json.loads((EVIDENCE / f"rounds-hold-{name}.json").read_text())
        ordinary = json.loads((EVIDENCE / f"ordinary-{name}.json").read_text())["all"]
        general = json.loads((EVIDENCE / f"hold-plain-{name}.json").read_text())["total"]
        outcomes[name] = dict(
            exact={k: r["exact"] for k, r in table.items()},
            strict={k: v["outcome"] == "ok" for k, v in strict["sessions"].items()},
            same_effect={k: v == "ok" for k, v in workflow["sessions"].items()},
        )
        records[name] = dict(
            total=results(table.values()),
            handwritten=results(v for k, v in table.items() if k[0] != "xtest"),
            sets={s: results(v for k, v in table.items() if k[0] == s) for s in HOLD},
            contrasts=counts["contrasts"],
            sessions=workflow["totals"],
            ordinary=ordinary,
            continued=general,
        )
        r = records[name]
        assert r["sessions"]["all"]["strict"] == sum(outcomes[name]["strict"].values())
        assert r["sessions"]["all"]["same_effect"] == sum(outcomes[name]["same_effect"].values())
        print(name, r["total"]["exact"], r["sets"]["xtest"]["exact"], r["sessions"]["all"])
    for a, b in [("base", m) for m in MODELS[1:]] + [
        ("no_sequence", "edited"),
        ("random", "edited"),
    ]:
        pairs[a + "_vs_" + b] = {t: paired(outcomes[a][t], outcomes[b][t]) for t in outcomes[a]}
    out = dict(
        scope="Post hoc comparison of fixed checkpoints on independent transfer only.",
        records=records,
        pairs=pairs,
    )
    (EVIDENCE / "transfer-controls.json").write_text(
        json.dumps(out, indent=2, ensure_ascii=False) + "\n"
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=[*CONTROLS, "compare"])
    arg = ap.parse_args()
    lock = json.loads(LOCK.read_text())
    assert set(MODELS) == set(lock["models"])
    if arg.phase == "compare":
        summarize()
    else:
        measure(arg.phase, lock)
        compare(arg.phase, HOLD)
