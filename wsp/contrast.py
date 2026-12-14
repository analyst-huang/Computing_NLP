"""Counterfactual margin comparisons on independent prompts only.

No generation call sees these offsets. They can count survival of correct
first-token starts, not success of an unobserved continuation.
"""

import argparse
import json
from .probe import WORK, EVIDENCE, torch, CALL_ID
from .scope import mask
from .screen import compact


def decision(d):
    ix = mask(d, ("start", "abstain"))
    positive = d["target"][ix] == CALL_ID
    return dict(
        uid=[k for k, keep in zip(d["uid"], ix.tolist()) if keep],
        positive=positive,
        call=d["pred"][ix] == CALL_ID,
        margin=torch.where(positive, d["margin"][ix], -d["margin"][ix]),
    )


def point(y, successful, pred):
    return {
        "true_calls": int((y & pred).sum()),
        "false_calls": int((~y & pred).sum()),
        "prior_exact_openings_retained": int((successful & pred).sum()),
    }


def roc_auc(m, y):
    pairs = m[y, None] - m[~y][None, :]
    return float((pairs.gt(0).float() + pairs.eq(0).float() * 0.5).mean())


def match(baseline, target):
    # The closest point by false-call count, breaking ties by the smallest
    # absolute shift. Tied gaps are kept together.
    m = baseline["margin"]
    y = baseline["positive"]
    gaps = torch.unique(m[~y], sorted=True).tolist()
    boundaries = [gaps[0] - 1, gaps[-1] + 1] + [(a + b) / 2 for a, b in zip(gaps, gaps[1:])]
    options = [(abs(int(((m > v) & ~y).sum()) - target), abs(v), v) for v in boundaries]
    return min(options)[-1]


def comparison(baseline, edited, exact, threshold=None):
    y = baseline["positive"]
    assert torch.equal(y, edited["positive"]) and baseline["uid"] == edited["uid"]
    correct = y & baseline["call"] & torch.tensor([k in exact for k in baseline["uid"]])
    b, e = baseline["call"], edited["call"]
    if threshold is None:
        threshold = match(baseline, int((~y & e).sum()))
    result = dict(
        positive=int(y.sum()),
        negative=int((~y).sum()),
        base=point(y, correct, b),
        edit=point(y, correct, e),
        baseline_auc=roc_auc(baseline["margin"], y),
        edited_auc=roc_auc(edited["margin"], y),
        threshold=threshold,
        matched=point(y, correct, baseline["margin"] > threshold),
    )
    return result


def look(panel, data="xdev"):
    base = decision(compact(torch.load(WORK / f"scope-{data}.pt", weights_only=True)))
    records = (WORK / "probe" / f"{data}-base.jsonl").read_text().splitlines()
    exact = {r["uid"] for r in map(json.loads, records) if r["status"] == "ok"}
    table = {}
    for path in sorted((WORK / f"pred-{panel}").glob(f"*-{data}.pt")):
        edit = decision(torch.load(path, weights_only=True))
        result = comparison(base, edit, exact)
        code = path.stem[: -len(data) - 1]
        table[code] = result

        def fmt(r):
            return "/".join(
                str(r[k]) for k in ("false_calls", "true_calls", "prior_exact_openings_retained")
            )

        print(
            code,
            fmt(result["base"]),
            "->",
            fmt(result["edit"]),
            "vs",
            fmt(result["matched"]),
            "cut",
            round(result["threshold"], 3),
            "auc",
            round(result["edited_auc"], 5),
        )
    (EVIDENCE / f"bias-{panel}.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("panel")
    look(ap.parse_args().panel)
