"""Reversible forward tests of a fixed panel of mechanisms. No weight fitting."""

import argparse
import json
from pathlib import Path
import time
from .probe import WORK, EVIDENCE, torch, load_model
from .anchors import panel_frames
from .scope import inspect, mask
from .edits import head, variant


def panel(name):
    if name == "heads":
        # Chosen from design prompts by attention mass or direct attribution.
        groups = {
            "close": (24, [0, 1, 2]),
            "copy": (20, [14]),
            "copy2": (19, [5]),
            "schema": (23, [14]),
            "value": (24, [5]),
            "veto": (25, [0]),
            "veto2": (23, [6]),
            "user": (15, [9]),
            "comma": (26, [12]),
            "bridge": (24, [6]),
            "repeat": (24, [2, 3]),
            "late": (27, [14]),
            "value2": (22, [12]),
            "cue": (17, [1]),
        }
        return {
            k + sign: [head(layer, heads, scale)]
            for sign, scale in (("+", 1.35), ("-", 0.65))
            for k, (layer, heads) in groups.items()
        }
    raise ValueError(name)


def compare(base, edit):
    assert all(base[k] == edit[k] for k in ("uid", "role", "group"))
    assert torch.equal(base["target"], edit["target"])
    a, b = base["correct"], edit["correct"]
    summary = {}
    for role in ["ALL"] + sorted(set(base["role"])):
        ix = mask(base, None if role == "ALL" else role)
        delta = edit["margin"][ix] - base["margin"][ix]
        summary[role] = dict(
            n=int(ix.sum()),
            baseline=int(a[ix].sum()),
            gain=int((ix & ~a & b).sum()),
            loss=int((ix & a & ~b).sum()),
            delta=int(b[ix].sum() - a[ix].sum()),
            margin=round(float(delta.mean()), 4),
        )
    for key in ("uid",):

        def counts(correct):
            return {u for u, hit in zip(base[key], correct.tolist()) if not hit}

        wrong_base, wrong_edit = counts(a), counts(b)
        summary["complete"] = dict(
            n=len(set(base[key])),
            baseline=len(set(base[key])) - len(wrong_base),
            gain=len(wrong_base - wrong_edit),
            loss=len(wrong_edit - wrong_base),
            delta=len(wrong_base) - len(wrong_edit),
        )
    return summary


def compact(d):
    return {k: d[k] for k in ["uid", "role", "group", "target", "correct", "pred", "alt", "margin"]}


def line(s):
    return " ".join(
        f"{key} {s[key]['delta']:+d}"
        for key in [
            "ALL",
            "complete",
            "abstain",
            "start",
            "name",
            "key",
            "literal",
            "convert",
            "close",
            "comma",
            "more",
            "stop",
        ]
        if key in s
    )


def evaluate(name, plans, model, tok, datasets, factors=None):
    path = EVIDENCE / f"screen-{name}.json"
    results = json.loads(path.read_text()) if path.is_file() else {}
    subsets = {}
    for ds in datasets:
        f = panel_frames(ds, tok)
        cache = WORK / f"scope-{ds}.pt"
        if cache.is_file():
            base = compact(torch.load(cache, weights_only=True, map_location="cpu"))
        else:
            base = inspect(model, f, tok)
            torch.save(base, cache)
        subsets[ds] = f, base
    root = WORK / f"pred-{name}"
    root.mkdir(exist_ok=True)
    for identifier, specs in plans.items():
        if identifier in results:
            assert results[identifier]["specs"] == specs
            if all(
                ds in results[identifier] and (root / f"{identifier}-{ds}.pt").is_file()
                for ds in subsets
            ):
                continue
        start = time.monotonic()
        row = dict(results.get(identifier, {}), specs=specs)
        with variant(model, specs, factors):
            for ds, (f, ref) in subsets.items():
                y = inspect(model, f, tok)
                torch.save(y, root / f"{identifier}-{ds}.pt")
                row[ds] = compare(ref, y)
                print(identifier, ds, round(time.monotonic() - start, 1), line(row[ds]), flush=True)
        results[identifier] = row
        temp = path.with_suffix(".tmp")
        temp.write_text(json.dumps(results, indent=2) + "\n")
        temp.replace(path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--data", nargs="+", default=["dev", "xdev"])
    ap.add_argument("--plans", type=Path)
    ap.add_argument("--factors", type=Path)
    args = ap.parse_args()
    plans = json.loads(args.plans.read_text()) if args.plans else panel(args.name)
    factors = torch.load(args.factors, weights_only=True) if args.factors else None
    model, tok = load_model()
    evaluate(args.name, plans, model, tok, args.data, factors)
