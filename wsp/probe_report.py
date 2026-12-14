"""Paired end-to-end comparisons on *independent* prompts only."""

import argparse
import json
from collections import Counter, defaultdict
import re
from .probe import WORK, EVIDENCE
from .generate import dataset
from .formats import bare_call, usable


def responses(name, ds):
    path = WORK / "probe" / f"{ds}-{name}.jsonl"
    return list(map(json.loads, path.read_text().splitlines()))


def norm(x):
    if isinstance(x, dict):
        return {k: norm(v) for k, v in x.items()}
    if isinstance(x, list):
        return [norm(v) for v in x]
    if isinstance(x, str):
        if x.casefold() in ("false", "true"):
            return x.casefold() == "true"
        try:
            return float(x)
        except ValueError:
            return x.casefold()
    return x


def errors(case, record):
    if record["status"] != "args":
        return []
    calls = [
        json.loads(s)
        for s in re.findall(r"<tool_call>\n(.*?)\n</tool_call>", record["response"], re.DOTALL)
    ]
    byname = lambda seq: sorted(seq, key=lambda c: c["name"])
    flags = set()
    for x, y in zip(byname(calls), byname(case.calls)):
        assert x["name"] == y["name"]
        a, b = x["arguments"], y["arguments"]
        if a.keys() - b.keys():
            flags.add("extra")
        if b.keys() - a.keys():
            flags.add("missing")
        for k in a.keys() & b.keys():
            if norm(a[k]) != norm(b[k]):
                flags.add("value")
            elif a[k] != b[k]:
                flags.add("casing_or_coercion")
            elif json.dumps(a[k], sort_keys=True) != json.dumps(b[k], sort_keys=True):
                flags.add("numeric_representation")
    return sorted(flags)


def transitions(cases, base, edit):
    table = defaultdict(Counter)
    effects = []
    for c, a, b in zip(cases, base, edit, strict=True):
        assert c.uid == a["uid"] == b["uid"]
        flip = (b["status"] == "ok") - (a["status"] == "ok")
        ea, eb = errors(c, a), errors(c, b)
        effects.append(
            {
                "uid": c.uid,
                "family": c.family,
                "group": c.group,
                "delta": flip,
                "before": a["status"],
                "after": b["status"],
                "usable_delta": int(usable(b)) - int(usable(a)),
                "errors_before": ea,
                "errors_after": eb,
            }
        )
        for g in ["all", "positive" if c.calls else "negative", c.group]:
            t = table[g]
            t["n"] += 1
            t["base"] += a["status"] == "ok"
            t["edit"] += b["status"] == "ok"
            t["gains"] += flip > 0
            t["losses"] += flip < 0
            t["changed_text"] += a["response"] != b["response"]
            for rs, label in ((a, "before"), (b, "after")):
                t[label + "_bare_json"] += int(bare_call(rs["response"]))
                t[label + "_usable"] += int(usable(rs))
                for k in ("any", "first", "malformed", "truncated", "tokens"):
                    t[label + "_" + k] += int(rs[k])
                t[label + "_" + rs["status"]] += 1
            for lab, err in (("before", ea), ("after", eb)):
                for e in err:
                    t[lab + "_" + e] += 1
    return table, effects


def compare(name, sets):
    folder = WORK / "probe"
    totals = defaultdict(Counter)
    all_tables = {}
    effects = []
    for ds in sets:
        c, b, e = dataset(ds), responses("base", ds), responses(name, ds)
        rows, pair = transitions(c, b, e)
        all_tables[ds] = dict(sorted(rows.items()))
        effects.extend(pair)
        for k in ("all", "positive", "negative"):
            totals[k].update(rows[k])
        t = rows["all"]
        print(
            f"{ds:14} {t['base']} -> {t['edit']}/{t['n']} (+{t['gains']} -{t['losses']})",
            "exact calls",
            rows["positive"]["base"],
            "->",
            rows["positive"]["edit"],
            "false calls",
            rows["negative"]["before_any"],
            "->",
            rows["negative"]["after_any"],
        )
    suffix = "-".join(sets)
    (EVIDENCE / f"paired-{name}-{suffix}.json").write_text(
        json.dumps(dict(totals=totals, by_set=all_tables), indent=2) + "\n"
    )
    (folder / f"paired-{name}-{suffix}.jsonl").write_text(
        "".join(json.dumps(e, ensure_ascii=False) + "\n" for e in effects)
    )
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("datasets", nargs="+")
    args = ap.parse_args()
    totals = compare(args.name, args.datasets)
    print(totals["all"])
