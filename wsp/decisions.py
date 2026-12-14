"""Analyze when first-token correctness disagrees with eventual action."""

from collections import Counter, defaultdict
import argparse
import json
from .probe import EVIDENCE
from .probe_report import responses
from .formats import usable


def tally(a, b):
    out = defaultdict(Counter)
    for x, y in zip(a, b, strict=True):
        assert (x["uid"], x["group"], x["expected"]) == (y["uid"], y["group"], y["expected"])
        positive = bool(x["expected"])
        change = (y["status"] == "ok") - (x["status"] == "ok")
        early = int(positive == y["first"]) - int(positive == x["first"])
        for g in ["overall", "applicable" if positive else "unsupported", x["group"]]:
            c = out[g]
            c["n"] += 1
            c["wins"] += change > 0
            c["losses"] += change < 0
            c["improvement_at_start"] += early > 0
            c["regression_at_start"] += early < 0
            c["early_win_also_strict_win"] += early > 0 and change > 0
            c["early_win_but_strict_loss"] += early > 0 and change < 0
            c["early_loss_also_strict_loss"] += early < 0 and change < 0
            c["moved_correct_call_earlier"] += (
                positive and x["status"] == y["status"] == "ok" and early > 0
            )
            for t, r in [("base", x), ("edit", y)]:
                c[t + "_correct"] += r["status"] == "ok"
                c[t + "_usable"] += usable(r)
                c[t + "_call_first"] += r["first"]
                c[t + "_any"] += r["any"]
                c[t + "_correct_after_prose"] += positive and not r["first"] and r["status"] == "ok"
                c[t + "_late_calls"] += r["any"] and not r["first"]
                c[t + "_skipped"] += positive and not r["any"]
                c[t + "_spurious"] += not positive and r["any"]
    return out


def show(name, parts):
    report = {}
    for split in parts:
        rows = tally(responses("base", split), responses(name, split))
        report[split] = rows
        print(split, name)
        for g, r in sorted(rows.items()):
            if g in (
                "overall",
                "applicable",
                "unsupported",
                "neg_diff",
                "unless_act",
                "unless_skip",
                "when_act",
                "when_skip",
                "pos_same",
            ):
                print(
                    g,
                    *(
                        r[k]
                        for k in (
                            "n",
                            "base_call_first",
                            "edit_call_first",
                            "base_correct",
                            "edit_correct",
                            "wins",
                            "losses",
                            "moved_correct_call_earlier",
                        )
                    ),
                )
    (EVIDENCE / f"timing-{name}-{'-'.join(parts)}.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name")
    parser.add_argument("panels", nargs="+")
    args = parser.parse_args()
    show(args.name, args.panels)
