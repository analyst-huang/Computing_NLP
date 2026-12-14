"""Post-freeze audit of exact replay, different batch groupings and coverage."""

from collections import Counter
import hashlib
import json
from .benchmark import REPORTS, MODEL, only, contents, load_run
from .evaluate import WORK, LOCK, ROOT, hash_file


def fingerprint(rows):
    # Exclude measured latency, which cannot be reproduced by a different load.
    h = hashlib.sha256()
    for key, item in sorted(rows.items()):
        payload = {
            k: item.get(k)
            for k in ("id", "result", "input_token_count", "output_token_count", "truncated")
        }
        h.update((json.dumps(payload, sort_keys=True) + "\n").encode("utf-8"))
    return h.hexdigest()


def compare_replay(name, subset=False):
    folder = "subset" if subset else "full"
    current = WORK / name / "outputs" / folder
    earlier = ROOT / "outputs" / ("" if subset else "full")
    previous = earlier / "run_config.json"
    if not previous.exists():
        return {"available": False}
    config = json.loads((current / "run_config.json").read_text())
    if json.loads(previous.read_text()) != config:
        return {"available": True, "paired": False, "reason": "setup differs"}
    manifest = ROOT / "config/test_case_ids.json" if subset else current / "single_ids.json"
    if hash_file(manifest) != config["manifest_sha256"]:
        raise ValueError("Unexpected sample")
    table = {}
    totals = Counter()
    for cat, ids in json.loads(manifest.read_text()).items():
        a, b = [
            {
                r["id"]: r
                for r in contents(only(folder / "result" / MODEL, f"BFCL_v4_{cat}_result.json"))
            }
            for folder in (earlier, current)
        ]
        if not a.keys() == b.keys() == set(ids):
            raise RuntimeError("Baseline coverage differs")
        counts = Counter(n=len(ids))
        for uid in ids:
            for key in ("input_token_count", "result", "output_token_count", "truncated"):
                counts["changed_" + key] += a[uid][key] != b[uid][key]
        table[cat] = dict(**counts, prior_sha256=fingerprint(a), fresh_sha256=fingerprint(b))
        totals.update(counts)
    return dict(available=True, paired=True, totals=totals, categories=table)


def overlap(name):
    home = WORK / name / "outputs"
    totals = Counter()
    table = {}
    fixed = json.loads((ROOT / "config/test_case_ids.json").read_text())
    for cat, ids in fixed.items():
        x, ex = load_run(home / "full", cat)
        y, ey = load_run(home / "subset", cat)
        if not set(y) == set(ids) <= set(x):
            raise ValueError("Subset ID mismatch")
        counts = Counter(n=len(ids))
        for uid in ids:
            assert x[uid]["input_token_count"] == y[uid]["input_token_count"]
            counts["text_changed"] += x[uid]["result"] != y[uid]["result"]
            counts["correct_full"] += uid not in ex
            counts["correct_fixed"] += uid not in ey
            counts["full_only"] += uid not in ex and uid in ey
            counts["fixed_only"] += uid not in ey and uid in ex
        table[cat] = counts
        totals.update(counts)
    return dict(categories=table, totals=totals)


def main():
    if not LOCK.exists():
        raise RuntimeError("Study has not been frozen")
    report = {
        "prior_baseline": {
            tag: compare_replay("base", tag == "fixed") for tag in ("single", "fixed")
        },
        "batch_grouping": {name: overlap(name) for name in ("base", "edited")},
    }
    for group, results in report.items():
        for name, row in results.items():
            print(group, name, dict(row.get("totals", row)))
    (REPORTS / "replay.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
