"""Compare frozen interventions on identical IDs after official scoring.

Treat correctness as binary. Quantify the non-additive term of the two
individual editing operations, and then the conditional contribution of
waiting. Never feed these diagnostics into model selection.
"""

from collections import Counter
import csv
import json
from .evaluate import LOCK
from .benchmark import REPORTS
from .paired import summarize

MODELS = ("base", "opening", "arguments", "no_sequence", "edited", "random")


def aligned():
    manifest = json.loads(LOCK.read_text())["models"]
    assert set(MODELS) <= manifest.keys()
    table = {}
    for tag in MODELS[1:]:
        source = REPORTS / f"bfcl-single-base-vs-{tag}.csv"
        with source.open() as stream:
            rows = list(csv.DictReader(stream))
        if table:
            assert table.keys() == {r["id"] for r in rows}
        assert len(set(r["id"] for r in rows)) == len(rows)
        for row in rows:
            uid = row["id"]
            meta = {k: row[k] for k in ("id", "category", "cluster")}
            meta["base"] = int(row["base"])
            record = table.setdefault(uid, dict(**meta))
            assert all(record[k] == v for k, v in meta.items())
            record[tag] = int(row["edit"])
    return list(table.values())


def contrast(data, a, b):
    results = summarize(
        [dict(category=r["category"], cluster=r["cluster"], base=r[a], edit=r[b]) for r in data]
    )
    return results


def effects(rows):
    # Signed difference of differences. In a count metric interaction can
    # result from the binary outcome as well as from model computation.
    differences = Counter(
        r["no_sequence"] - r["opening"] - r["arguments"] + r["base"] for r in rows
    )
    changes = Counter()
    patterns = Counter("".join(str(r[k]) for k in MODELS) for r in rows)
    for row in rows:
        if row["base"] == row["edited"]:
            continue
        label = "gains" if row["edited"] else "losses"
        if row["edited"] != row["no_sequence"]:
            who = "requires_sequence_in_combination"
        elif row["edited"] == row["opening"] and row["edited"] == row["arguments"]:
            who = "either_component_alone"
        elif row["edited"] == row["opening"]:
            who = "opening_alone_also"
        elif row["edited"] == row["arguments"]:
            who = "arguments_alone_also"
        else:
            who = "joint_only"
        changes[label + "_" + who] += 1
    return {
        "n": len(rows),
        "correct": {tag: sum(row[tag] for row in rows) for tag in MODELS},
        "interaction": dict(
            counts=sorted(differences.items()), net=sum(z * n for z, n in differences.items())
        ),
        "sequence_given_both": contrast(rows, "no_sequence", "edited"),
        "argument_given_opening": contrast(rows, "opening", "no_sequence"),
        "opening_given_argument": contrast(rows, "arguments", "no_sequence"),
        "edited_vs_shuffled": contrast(rows, "random", "edited"),
        "paired_patterns": dict(sorted(patterns.items())),
        "where_observed": changes,
    }


def main():
    rows = aligned()
    splits = {
        "all": rows,
        "AST": [r for r in rows if not r["category"].endswith("relevance")],
        "irrelevance_both": [r for r in rows if r["category"].endswith("irrelevance")],
        "parallel_all": [r for r in rows if "parallel" in r["category"]],
    }
    parts = {k: effects(v) for k, v in splits.items()}
    table = {
        cat: effects([r for r in rows if r["category"] == cat])
        for cat in sorted({r["category"] for r in rows})
    }
    for k, v in parts.items():
        print(k, v["correct"], "interaction", v["interaction"]["net"])
    with (REPORTS / "effects.csv").open("w") as stream:
        w = csv.DictWriter(stream, fieldnames=["id", "category", "cluster", *MODELS])
        w.writeheader()
        w.writerows(rows)
    (REPORTS / "effects.json").write_text(
        json.dumps(dict(order=MODELS, groups=parts, categories=table), indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
