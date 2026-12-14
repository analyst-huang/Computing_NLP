"""Descriptive taxonomy on independent development, never on BFCL.

After exact matches, align repeated names by the fewest field-level
differences. Do not infer argument interchangeability or change the score.
No training, inference, text recording, or model access.
"""

from argparse import ArgumentParser
from itertools import permutations
from collections import Counter, defaultdict
import json, re
from .common import OUT, save
from .free import cases, probe_path
from wsp.generate import canonical
from .summary import rows
from .stimuli import resources


def enc(v):
    return json.dumps(v, sort_keys=True, ensure_ascii=False)


def compare(p, q):
    wrong = [k for k in sorted(p.keys() & q.keys()) if enc(p[k]) != enc(q[k])]
    return (sorted(p.keys() - q.keys()), sorted(q.keys() - p.keys()), wrong)


def align(want, hyp):
    groups = defaultdict(list)
    for x in want:
        groups[x["name"]].append(x["arguments"])
    assert Counter(q["name"] for q in hyp) == Counter(q["name"] for q in want)
    for name, required in groups.items():
        received = [x["arguments"] for x in hyp if x["name"] == name]
        if len(required) > 7:
            raise ValueError("Use assignment for large repetitions")

        def cost(ys):
            return sum(len(c) for p, q in zip(required, ys) for c in compare(p, q))

        best = min(permutations(received), key=cost)
        for p, q in zip(required, best):
            yield name, p, q


def classify(a, b):
    if type(a) != type(b):
        return (
            "number_rendering"
            if type(a) in (float, int) and type(b) in (float, int) and a == b
            else "type"
        )
    if isinstance(a, str):
        if a.strip().casefold() == b.strip().casefold():
            return "case_or_whitespace"
        if re.sub(r"[\W_]", "", a.casefold()) == re.sub(r"[\W_]", "", b.casefold()):
            return "punctuation"
        if a.casefold() in b.casefold() or b.casefold() in a.casefold():
            return "substring"
        return "substitution"
    return type(a).__name__


def audit(panel, name, device):
    tk, fmt = resources()
    facts = rows(name, panel, device)
    signals = Counter()
    details = Counter()
    names = Counter()
    sums = Counter()
    extra_positions = Counter()
    raw = list(
        map(json.loads, probe_path(name, panel, device).read_text().splitlines())
    )
    for c, a, b in zip(cases(panel), raw, facts, strict=True):
        assert c.uid == a["uid"] == b.uid
        sums[b.state] += 1
        if b.raw != "args":
            continue
        calls = fmt._extract_tool_calls(a["response"])
        assert canonical(calls) != canonical(c.calls)
        kind = set()
        features = set()
        for tool, p, q in align(c.calls, calls):
            lost, extra, wrong = compare(p, q)
            if not (lost or extra or wrong):
                continue
            schema = next(t["parameters"] for t in c.tools if t["name"] == tool)
            required = set(schema.get("required", []))
            known = set(schema["properties"])
            if extra and not (lost or wrong):
                order = list(q)
                j = min(order.index(k) for k in extra)
                prior = type(q[order[j - 1]]).__name__ if j else "start"
                stop = "last" if set(order[j:]) == set(extra) else "between"
                label = (
                    "required"
                    if order[j] in required
                    else "optional" if order[j] in known else "unknown"
                )
                extra_positions[(label, prior, stop)] += 1
            for k in lost:
                kind.add("missing")
                features.add("needed_required" if k in required else "needed_optional")
            for k in extra:
                kind.add("extra")
                features.add(
                    "unknown_field"
                    if k not in known
                    else "extra_required" if k in required else "extra_optional"
                )
            for k in wrong:
                kind.add("value")
                features.add(classify(p[k], q[k]))
            names[tool] += 1
        assert kind
        signals["+".join(sorted(kind))] += 1
        details.update(features)
    return dict(
        n=len(raw),
        raw_args=sum(signals.values()),
        strict=sums,
        signals=signals,
        details=details,
        concentration=sorted(names.values(), reverse=True),
        position_per_call={":".join(k): v for k, v in extra_positions.items()},
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument(
        "panels",
        nargs="+",
        choices=["xdev", "fields", "field_pairs", "param", "role", "cube", "goal"],
    )
    p.add_argument("--names", nargs="+", default=["base"])
    p.add_argument("--scope", required=True)
    p.add_argument("--device", default="cuda")
    a = p.parse_args()
    result = {n: {k: audit(k, n, a.device) for k in a.panels} for n in a.names}
    for name, p in result.items():
        for key, d in p.items():
            print(
                name,
                key,
                d["raw_args"],
                dict(d["signals"]),
                dict(d["details"]),
                flush=True,
            )
    save(OUT / f"argument-audit-{a.device}-{a.scope}.json", result)
