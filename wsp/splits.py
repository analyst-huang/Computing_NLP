"""Count and fingerprint independent tool prompts without distributing them.

This has no access to BFCL test data. Repeated tasks within a split are
reported, because a fixed first request can lead to different later actions.
A zero prompt intersection does not prove semantic independence.
"""

import hashlib
import json
from itertools import combinations
from .anchors import select
from .generate import dataset
from .probe import EVIDENCE, formatter
from .validation import HOLD

DESIGN = ("design", "empty_design", "slot_design", "wait_design")
DEV = (
    "xdev",
    "dev",
    "flow",
    "mix",
    "arg",
    "slot_dev",
    "empty_dev",
    "bundle_dev",
    "dep_dev",
    "wait_dev",
    "if_dev",
    "polarity_dev",
    "prod_dev",
)


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def summarize(problems, handler):
    prompts = [digest(c.prompt(handler)) for c in problems]
    tools = {t["name"].casefold() for c in problems for t in c.tools}
    messages = {digest(json.dumps(c.messages, sort_keys=True)) for c in problems}
    records = [
        {"id": c.uid, "prompt": h, "target": c.calls}
        for c, h in zip(problems, prompts, strict=True)
    ]
    stats = dict(
        questions=len(problems),
        applicable=sum(bool(c.calls) for c in problems),
        distinct_prompts=len(set(prompts)),
        distinct_histories=len(messages),
        distinct_tools=len(tools),
        ordered_id_prompt_and_reference_sha256=digest(json.dumps(records, sort_keys=True)),
    )
    return stats, {"prompts": set(prompts), "histories": messages, "tools": tools}


def main():
    handler = formatter()
    results, coverage = {}, {}

    def build(key, problems):
        results[key], coverage[key] = summarize(problems, handler)

    for label, names, fn in (
        ("construction", DESIGN, select),
        ("development", DEV, dataset),
        ("transfer", HOLD, dataset),
    ):
        merged = []
        for name in names:
            q = fn(name)
            build(name, q)
            merged.extend(q)
        build(label, merged)
        print(label, results[label])
    overlaps = {}
    for a, b in [*combinations(("construction", "development", "transfer"), 2), ("xdev", "xtest")]:
        values = {k: len(coverage[a][k] & coverage[b][k]) for k in coverage[a]}
        overlaps[a + " vs " + b] = values
        print(a, b, values)
    assert not overlaps["xdev vs xtest"]["tools"]
    report = {
        "description": "Handwritten construction data for the selected recipe. Independent generated-response panels exclude simulator sessions, extra exploratory probes, and plain text checks.",
        "sets": results,
        "overlap": overlaps,
    }
    dups = overlapping()
    report["repeated_history_cases"] = {
        "count": len(dups),
        "sha256": digest(json.dumps(sorted(dups))),
        "by_set": {name: sum(which == name for which, uid in dups) for name in HOLD},
    }
    (EVIDENCE / "independent-splits.json").write_text(json.dumps(report, indent=2) + "\n")


def history(case):
    return digest(json.dumps(case.messages, sort_keys=True))


def overlapping():
    seen = {history(c) for name in DEV for c in dataset(name)}
    seen.update(history(c) for name in DESIGN for c in select(name))
    return {(name, c.uid) for name in HOLD for c in dataset(name) if history(c) in seen}


def sensitivity():
    """Paired audit retaining the entire transfer set and marking overlaps."""
    from collections import Counter
    from .formats import usable
    from .probe_report import responses
    from .evaluate import LOCK

    if not LOCK.is_file():
        raise ValueError("Wait for the freeze")
    duplicates = overlapping()
    expected = json.loads((EVIDENCE / "independent-splits.json").read_text())[
        "repeated_history_cases"
    ]
    assert digest(json.dumps(sorted(duplicates))) == expected["sha256"]
    output = {k: Counter() for k in ("full", "new_history", "overlap")}
    for name in HOLD:
        for c, b, e in zip(
            dataset(name), responses("base", name), responses("edited", name), strict=True
        ):
            assert b["uid"] == e["uid"] == c.uid
            for group in ("full", "overlap" if (name, c.uid) in duplicates else "new_history"):
                count = output[group]
                count["n"] += 1
                count["base"] += b["status"] == "ok"
                count["edited"] += e["status"] == "ok"
                count["gain"] += b["status"] != "ok" and e["status"] == "ok"
                count["loss"] += b["status"] == "ok" and e["status"] != "ok"
                count["base_clean"] += usable(b)
                count["edited_clean"] += usable(e)
    assert output["new_history"] + output["overlap"] == output["full"]
    (EVIDENCE / "unique-histories.json").write_text(json.dumps(output, indent=2) + "\n")
    print(output)


if __name__ == "__main__":
    main()
