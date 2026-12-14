"""Additional transfer diagnostics, kept separate from the sealed endpoints.

Consume only the independent held-out probes. A group qualifies only if
every contrasting request in that group is usable. Domain summaries retain
overlap across panels, so a repeated domain contributes one total.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from hashlib import sha256
import json

from .formats import usable
from .probe import WORK, EVIDENCE
from .probe_report import responses
from .validation import HOLD, dataset


def groups(ds, c):
    # Multiple overlapping questions about a counterfactual set. Never pool these.
    if ds == "hold" and c.group in {"direct", "reverse", "swap_tool", "swap_query"}:
        yield "availability_all_four", c.family, 4
        yield "tool_swap", (c.family, c.group in {"direct", "swap_tool"}), 2
        yield "request_swap", (c.family, c.group in {"direct", "swap_query"}), 2
    if ds == "slot_hold" and c.group in {
        "all_required",
        "missing_field",
        "unspecified_optional",
        "supplied_optional",
    }:
        key = c.uid.removesuffix("_" + c.group)
        yield "required_optional_all_four", key, 4
        if c.group in {"missing_field", "unspecified_optional"}:
            yield "required_vs_optional_unspecified", key, 2
        if c.group in {"unspecified_optional", "supplied_optional"}:
            yield "optional_omitted_vs_supplied", key, 2
    if ds == "empty_hold":
        key = c.uid.removesuffix("_" + c.group)
        yield "no_args_value_and_explicit_default", key, 3
        if c.group != "one_arg":
            yield "no_args_vs_explicit_default", key, 2
    if ds == "wait_hold" and c.group in {"dependent", "independent"}:
        yield "dependent_vs_independent", c.family, 2
    if ds == "if_hold":
        yield "result_swapped", c.uid.rsplit("_", 1)[0], 2
    if ds == "prod_hold":
        prefix, i, f, sign, expected, actual = c.uid.split("_")
        yield "negation_and_result_all_four", (i, f, expected), 4
        yield "negation_swapped", (i, f, expected, actual), 2
        yield "result_swapped_with_polarity", (i, f, expected, sign), 2


def panel(ds):
    if ds in {"mix_hold", "flow_hold", "polarity_hold", "xtest"}:
        return ds
    return "common_12"


def structure():
    memberships = defaultdict(lambda: defaultdict(list))
    sizes = {}
    domains = defaultdict(lambda: defaultdict(list))
    for ds in HOLD:
        for c in dataset(ds):
            key = (ds, c.uid)
            if ds != "xtest":
                assert c.family
                domains[panel(ds)][c.family].append(key)
            for label, k, n in groups(ds, c):
                memberships[label][k].append(key)
                assert n == sizes.setdefault(label, n)
    for label, groups_here in memberships.items():
        assert all(len(set(block)) == len(block) == sizes[label] for block in groups_here.values())
    return memberships, domains, sizes


def counts(observations):
    totals = Counter(n=len(observations))
    for a, b in observations:
        totals.update(base=int(a), edited=int(b), gains=int(b and not a), losses=int(a and not b))
    totals["net"] = totals["edited"] - totals["base"]
    assert totals["gains"] - totals["losses"] == totals["net"]
    return dict(totals)


def compare(status, memberships, domains, sizes):
    report = dict(
        metric="usable end-to-end decision, all members must pass on paired contrast sets",
        contrasts={},
        handwritten_domains={},
    )
    for label, blocks in memberships.items():
        pairs = [
            tuple(all(status[k][j] for k in block) for j in range(2)) for block in blocks.values()
        ]
        report["contrasts"][label] = dict(size=sizes[label], **counts(pairs))
    for ds, blocks in domains.items():
        row = {key: counts([status[k] for k in block]) for key, block in sorted(blocks.items())}
        t = counts([status[k] for block in blocks.values() for k in block])
        net = [v["net"] for v in row.values()]
        report["handwritten_domains"][ds] = dict(
            total=t,
            better=sum(v > 0 for v in net),
            worse=sum(v < 0 for v in net),
            unchanged=net.count(0),
            min_leave_one_out_net=t["net"] - max(net),
            max_leave_one_out_net=t["net"] - min(net),
            domains=row,
        )
    return report


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--check-structure", action="store_true")
    args = ap.parse_args()
    memberships, domains, sizes = structure()
    if args.check_structure:
        print({label: (len(v), sizes[label]) for label, v in memberships.items()})
        print({k: len(v) for k, v in domains.items()})
        return
    status, audits, failures = {}, [], []
    for ds in HOLD:
        for c, a, b in zip(
            dataset(ds), responses("base", ds), responses("edited", ds), strict=True
        ):
            assert a["uid"] == b["uid"] == c.uid
            key = (ds, c.uid)
            assert key not in status
            status[key] = usable(a), usable(b)
            if not c.calls and sorted([a["status"], b["status"]]) == ["ok", "spurious"]:
                tag = "gain" if b["status"] == "ok" else "loss"
                txt = b["response"] if tag == "gain" else a["response"]
                audits.append(
                    dict(
                        review_id=f"R{len(audits)+1:03}",
                        change=tag,
                        panel=ds,
                        group=c.group,
                        prose_sha256=sha256(txt.encode()).hexdigest(),
                        usable=usable(b if tag == "gain" else a),
                        context=c.messages,
                        tools=c.tools,
                        text=txt,
                        spurious=a["response"] if tag == "gain" else b["response"],
                    )
                )
            if c.calls and status[key] == (True, False):
                failures.append(
                    dict(
                        panel=ds,
                        group=c.group,
                        uid=c.uid,
                        context=c.messages,
                        expected=c.calls,
                        original=a["response"],
                        edited=b["response"],
                        reason=b["status"],
                    )
                )
    assert len(status) == 1904
    report = compare(status, memberships, domains, sizes)
    report["all"] = counts(list(status.values()))
    report["prose_review"] = [
        {k: v for k, v in row.items() if k not in ("context", "tools", "text", "spurious")}
        for row in audits
    ]
    (WORK / "review-prose.jsonl").write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in audits)
    )
    (WORK / "review-failures.jsonl").write_text(
        "".join(json.dumps(a, ensure_ascii=False) + "\n" for a in failures)
    )
    out = EVIDENCE / "transfer-audit.json"
    out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(report["all"])
    for k, v in report["contrasts"].items():
        print(k, v["base"], v["edited"], v["n"], v["gains"], v["losses"])
    print("Review", Counter(r["change"] for r in audits), len(failures))


if __name__ == "__main__":
    main()
