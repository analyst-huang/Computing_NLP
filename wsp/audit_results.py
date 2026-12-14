"""Check the published numbers without a GPU, BFCL installation or answers.

Uses the Python 3.10 standard library. The paired CSVs already contain official
binary labels. This is an independent arithmetic consistency check, not a
substitute for repeating generation and scoring in the pinned environment.
"""

import argparse
from collections import Counter, defaultdict
import csv
from fractions import Fraction
import hashlib
import json
from math import comb, isclose
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
E = ROOT / "wsp/evidence"


def read(path):
    with path.open() as stream:
        return json.load(stream)


def same(a, b):
    if isinstance(a, float):
        assert isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), (a, b)
    else:
        assert a == b, (a, b)


def checked_hashes():
    lock = read(E / "LOCK.json")
    records = {**lock["sources"], **lock["evidence"]}
    for s in (E / "supplement.sha256").read_text().splitlines():
        digest, rel = s.split(maxsplit=1)
        records[rel] = digest
    for rel, digest in records.items():
        same(hashlib.sha256((ROOT / rel).read_bytes()).hexdigest(), digest)
    return len(records)


def check_count(rows, statistics):
    # Counts, two-sided exact discordance p, and format sensitivity.
    counts = Counter((int(r["base"]), int(r["edit"])) for r in rows)
    good = counts[1, 1]
    w, l = counts[0, 1], counts[1, 0]
    n = sum(counts.values())
    p = Fraction(sum(comb(w + l, i) for i in range(min(w, l) + 1)), 2 ** (w + l))
    values = dict(
        n=n,
        base=good + l,
        edit=good + w,
        gains=w,
        losses=l,
        net=w - l,
        delta_pp=100 * (w - l) / n,
        exact_mcnemar_p=float(min(2 * p, 1)),
        changed_responses=sum(r["text_changed"] == "True" for r in rows),
    )
    for tag in ("base", "edit"):
        values[tag + "_pct"] = 100 * values[tag] / n
        for r in rows:
            assert r[tag] in ("0", "1")
            assert bool(r[tag + "_error"]) == (r[tag] == "0")
        if {r["group"] for r in rows} == {"single"}:
            values[tag + "_correct_clean"] = sum(
                r[tag] == "1"
                and r[tag + "_parse"] in ("call", "text")
                and r[tag + "_truncated"] == "False"
                for r in rows
            )
    for k, v in values.items():
        same(v, statistics[k])
    return values


def components(bycat, tag):
    def rate(c):
        items = bycat[c]
        return Fraction(sum(int(r[tag]) for r in items), len(items))

    simple = mean(rate("simple_" + s) for s in ("python", "java", "javascript"))
    live = [
        r
        for c in ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple"]
        for r in bycat[c]
    ]
    scores = {
        "non_live_ast": (
            mean([simple, rate("multiple"), rate("parallel"), rate("parallel_multiple")]),
            10,
        ),
        "live_ast": (Fraction(sum(int(r[tag]) for r in live), len(live)), 10),
        "irrelevance_mean": (mean([rate("irrelevance"), rate("live_irrelevance")]), 10),
        "live_relevance": (rate("live_relevance"), 0),
    }
    for label, prefix, weight, n in (("multi", "multi_turn_", 30, 4), ("memory", "memory_", 20, 3)):
        found = [rate(c) for c in bycat if c.startswith(prefix)]
        if found:
            same(len(found), n)
            scores[label] = (mean(found), weight)
    return scores


def check_one(name, history):
    path = E / (name + ".csv")
    with path.open() as stream:
        rows = list(csv.DictReader(stream))
    report = read(path.with_suffix(".json"))
    scope = "subset" if name.startswith("bfcl-subset-") else "full"
    same(report["protocol"], read(E / "inference.json")[scope])
    bycat = defaultdict(list)
    groups = defaultdict(list)
    ids = set()
    tags = name.split("-", 2)[2].split("-vs-")
    for r in rows:
        c = r["category"]
        assert r["id"] not in ids
        ids.add(r["id"])
        bycat[c].append(r)
        groups[r["group"]].append(r)
        if r["group"] == "single":
            groups["live" if c.startswith("live_") else "non_live"].append(r)
            if c.endswith("irrelevance"):
                groups["irrelevant"].append(r)
            elif c != "live_relevance":
                groups["AST"].append(r)
        for field, tag in zip(("base", "edit"), tags, strict=True):
            key = scope, tag, r["id"]
            record = (
                c,
                r["group"],
                r["cluster"],
                r[field],
                tuple(
                    sorted(
                        (k.removeprefix(field + "_"), v)
                        for k, v in r.items()
                        if k.startswith(field + "_")
                    )
                ),
            )
            same(record, history.setdefault(key, record))
    if "multi" in groups:
        groups["local"] = rows
    same(set(bycat), set(report["categories"]))
    same(set(groups), set(report["groups"]))
    for c, block in bycat.items():
        check_count(block, report["categories"][c])
    for k, block in groups.items():
        check_count(block, report["groups"][k])
    same(len(groups["single"]), 366 if scope == "subset" else 3641)
    out = dict(rows=len(rows), categories=len(bycat))
    if scope == "full":
        x, y = [components(bycat, tag) for tag in ("base", "edit")]
        same(set(x), set(report["measured_components"]))
        contribution = Fraction(0)
        for k, (a, w) in x.items():
            b = y[k][0]
            for field, v in dict(
                base_pct=a * 100,
                edit_pct=b * 100,
                delta_pp=(b - a) * 100,
                weight=w / 100,
                contribution_pp=w * (b - a),
            ).items():
                same(float(v), report["measured_components"][k][field])
            contribution += w * (b - a)
        out.update(
            observed_weight=sum(w for _, w in x.values()) / 100,
            measured_contribution_pp=float(contribution),
        )
    return out, rows


def transitions(rows):
    table = defaultdict(Counter)
    lost = defaultdict(Counter)
    won = defaultdict(Counter)
    for r in rows:
        t = r["transition"]
        k = {"01": "gain", "10": "loss", "11": "correct_both", "00": "incorrect_both"}[
            r["base"] + r["edit"]
        ]
        table[t][k] += 1
        if k == "loss":
            lost[t][r["edit_error"]] += 1
        if k == "gain":
            won[t][r["base_error"]] += 1
    return {
        t: dict(n=sum(v.values()), outcomes=v, gain_errors=won[t], loss_errors=lost[t])
        for t, v in sorted(table.items())
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--partial", action="store_true", help="Allow incomplete comparisons while generation runs."
    )
    ap.add_argument(
        "--record", action="store_true", help="Write the cross-tabs in the experiment directory."
    )
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run with Python assertions enabled")
    n = checked_hashes()
    summary = dict(sealed_and_supplementary_digests=n, comparisons={}, single_transition_tables={})
    history = {}
    matches = sorted(E.glob("bfcl-*-vs-*.csv"))
    assert matches
    for path in matches:
        name = path.stem
        result, rows = check_one(name, history)
        summary["comparisons"][name] = result
        if name.startswith("bfcl-single-"):
            summary["single_transition_tables"][name] = transitions(rows)
        print(name, result)
    if not args.partial:
        for tag in ("opening", "arguments", "no_sequence", "random", "edited"):
            assert "bfcl-single-base-vs-" + tag in summary["comparisons"]
        for scope in ("full", "subset"):
            assert "bfcl-" + scope + "-base-vs-edited" in summary["comparisons"]
        # All labels and transition counts have to match the full evaluation.
        a, b = [read(E / f"bfcl-{scope}-base-vs-edited.json") for scope in ("single", "full")]
        for key in ("categories", "groups"):
            for k, expected in a[key].items():
                same(expected, b[key][k])
        for scope, tag, uid in history:
            if scope == "subset":
                assert ("full", tag, uid) in history
        with (E / "effects.csv").open() as fp:
            effects = list(csv.DictReader(fp))
        same(len(effects), 3641)
        same(len({r["id"] for r in effects}), len(effects))
        for r in effects:
            for tag in ("base", "opening", "arguments", "no_sequence", "edited", "random"):
                same(r[tag], history["full", tag, r["id"]][3])
        truth = read(E / "effects.json")["groups"]["all"]
        same({tag: sum(int(r[tag]) for r in effects) for tag in truth["correct"]}, truth["correct"])
        totals = truth["correct"]
        same(
            totals["no_sequence"] - totals["arguments"] - totals["opening"] + totals["base"],
            truth["interaction"]["net"],
        )
        same(totals["edited"] - totals["no_sequence"], truth["sequence_given_both"]["net"])
    content = json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    out = E / "result-checks.json"
    if args.record and not args.partial:
        out.write_text(content)
    elif out.exists() and not args.partial:
        same(out.read_text(), content)
    print(
        "Passed",
        n,
        "file digests,",
        len(matches),
        "paired tables,",
        len(history),
        "unique outcomes.",
    )


if __name__ == "__main__":
    main()
