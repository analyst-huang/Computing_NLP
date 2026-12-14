"""Reproduce a development comparison from base weights and catalog factors.

The runner ignores activation caches and writes no evidence. Each panel was
run against a fixed set of independent prompts. A named intervention can be
queried with the original comparison set, or a subset of those diagnostics.
"""

import argparse
import json
from .catalog import read
from .edits import variant
from .anchors import panel_frames
from .scope import inspect
from .screen import compare
from .probe import load_model, EVIDENCE


def check(names, data):
    recipes, bank = read()
    requests = {}
    for key in names:
        panel, code = key.split("/", 1)
        file = EVIDENCE / f"screen-{panel}.json"
        record = json.loads(file.read_text())[code]
        if recipes[key] != record["specs"]:
            raise RuntimeError(f"Inconsistent recipe for {key}")
        sets = data or [k for k in record if k != "specs"]
        for split in sets:
            if split not in record or split == "specs":
                raise ValueError(f"Unmeasured panel {key}/{split}")
            requests.setdefault(split, []).append((key, record[split]))
    model, tok = load_model()
    errors = 0
    for ds, comparisons in requests.items():
        items = panel_frames(ds, tok)
        reference = inspect(model, items, tok)
        for label, expected in comparisons:
            with variant(model, recipes[label], bank):
                observation = inspect(model, items, tok)
            stats = compare(reference, observation)
            mismatch = [
                k for k in sorted(set(stats) | set(expected)) if stats.get(k) != expected.get(k)
            ]
            print(label, ds, stats["complete"], "mismatches", mismatch, flush=True)
            errors += len(mismatch)
    if errors:
        raise RuntimeError(f"{errors} decision summaries differ from the stored observations")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("recipes", nargs="+", help="One or more screen/recipe labels from the catalog")
    ap.add_argument("--data", nargs="+", help="Subset of originally measured diagnostic panels")
    args = ap.parse_args()
    check(args.recipes, args.data)
