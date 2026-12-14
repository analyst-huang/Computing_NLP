"""Post-freeze trajectory audit on generated dialogue responses only.

This counts emitted tagged calls, not successful executions. An identical
retry can be reasonable. Raw prompts, memory contents and answers are not
exported. The official scorer alone supplies pass/fail information.
"""

import argparse
from collections import Counter
import json
from .benchmark import REPORTS, MODEL, categories, contents, load_run, only, parsed
from .evaluate import WORK, LOCK


def describe(row):
    result = row["result"]
    if not isinstance(result, list):
        return Counter(non_list=1), ()
    n = Counter(sessions=1, turns=len(result))
    signatures = []
    for turn in result:
        history = []
        prev = None
        count = 0
        for text in turn:
            if not isinstance(text, str):
                n["non_text"] += 1
                continue
            mode, calls = parsed(text)
            n["steps"] += 1
            n["format_" + mode] += 1
            key = tuple(sorted(json.dumps(c, sort_keys=True) for c in calls))
            history.append((mode, key))
            if calls:
                count += len(calls)
                n["steps_with_calls"] += 1
                n["multiple_call_steps"] += len(calls) > 1
                n["calls_after_prose"] += not text.lstrip().startswith("<tool_call>")
                n["immediate_identical_retries"] += key == prev
                n["arguments"] += sum(len(next(iter(c.values()))) for c in calls)
            prev = key
        signatures.append(tuple(history))
        n["calls"] += count
        n["turns_without_a_call"] += count == 0
        n["turns_with_multiple_steps"] += len(turn) > 1
    for k in ["input_token_count", "output_token_count"]:
        if k in row:
            n[k] = int(sum(sum(seq) for seq in row[k]))
    return n, tuple(signatures)


def pairs(a, b, ex=None, ey=None):
    assert a.keys() == b.keys()
    counters = {"base": Counter(), "edit": Counter(), "pairs": Counter()}
    for uid in sorted(a):
        x, y = a[uid], b[uid]
        c, h = describe(x)
        d, k = describe(y)
        counters["base"].update(c)
        counters["edit"].update(d)
        counts = counters["pairs"]
        counts["n"] += 1
        counts["text_changed"] += x["result"] != y["result"]
        counts["call_or_format_path_changed"] += h != k
        counts["calls_more"] += d["calls"] > c["calls"]
        counts["calls_fewer"] += d["calls"] < c["calls"]
        if ex is not None:
            gain, loss = uid in ex and uid not in ey, uid in ey and uid not in ex
            counts["gains"] += gain
            counts["losses"] += loss
            counts["gains_with_identical_path"] += gain and h == k
            counts["losses_with_identical_path"] += loss and h == k
            counts["gains_with_identical_text"] += gain and x["result"] == y["result"]
            counts["losses_with_identical_text"] += loss and x["result"] == y["result"]
    return counters


def total(records):
    return {field: sum((r[field] for r in records), Counter()) for field in records[0]}


def prerequisite(folder, category):
    path = only(folder / "result" / MODEL, f"BFCL_v4_{category}_prereq_result.json")
    items = list(contents(path))
    rows = {x["id"]: x for x in items}
    assert len(rows) == len(items) and not any("traceback" in x for x in items)
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="base")
    ap.add_argument("--edit", default="edited")
    args = ap.parse_args()
    if not LOCK.is_file():
        raise ValueError("Run only after the freeze")
    a, b = [WORK / tag / "outputs/full" for tag in (args.base, args.edit)]
    reports = {"categories": {}, "groups": {}}
    for family in ("multi", "memory"):
        categories_here = categories()[family]
        by_group = []
        prereqs = []
        for cat in categories_here:
            x, ex = load_run(a, cat)
            y, ey = load_run(b, cat)
            row = pairs(x, y, ex, ey)
            if family == "memory":
                prior = pairs(prerequisite(a, cat), prerequisite(b, cat))
                reports["categories"][cat + "_prereq"] = prior
                prereqs.append(prior)
            reports["categories"][cat] = row
            by_group.append(row)
        reports["groups"][family] = total(by_group)
        if prereqs:
            reports["groups"]["prerequisites"] = total(prereqs)
    for g, r in reports["groups"].items():
        print(
            g,
            "calls",
            r["base"]["calls"],
            r["edit"]["calls"],
            "steps",
            r["base"]["steps"],
            r["edit"]["steps"],
            "n",
            r["pairs"]["n"],
        )
    (REPORTS / f"trajectories-{args.base}-vs-{args.edit}.json").write_text(
        json.dumps(reports, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
