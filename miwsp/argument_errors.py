"""Post-hoc field diagnostics on the independent xLAM development panel.

Align repeated calls of the same name to minimize discrepancies. No row in
this panel is used to form a weight or activation direction. Save only counts.
The official and independent exact comparators are unchanged.
"""

from collections import Counter, defaultdict
from argparse import ArgumentParser
from functools import lru_cache
import json, re
from .free import cases, probe_path, outcome
from .common import OUT, save, digest
from .stimuli import resources


def key(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def diff(ref, pred):
    fields = ref.keys() | pred.keys()
    return [
        (k, "added" if k not in ref else "absent" if k not in pred else "value")
        for k in sorted(fields)
        if k not in ref or k not in pred or key(ref[k]) != key(pred[k])
    ]


def align(actual, expected):
    assert len(actual) == len(expected)
    names = {z["name"] for z in actual}
    for name in sorted(names):
        r = [z["arguments"] for z in expected if z["name"] == name]
        p = [z["arguments"] for z in actual if z["name"] == name]
        n = len(r)
        assert n == len(p) and n < 19

        # Exact assignment for diagnostics, preferring whole call matches.
        @lru_cache(maxsize=None)
        def assign(left):
            i = n - len(left)
            if not left:
                return 0, ()

            def choose(j):
                u, v = assign(tuple(k for k in left if k != j))
                faults = diff(r[i], p[j])
                return u + len(faults) + int(bool(faults)), (j,) + v

            return min(choose(j) for j in left)

        _, path = assign(tuple(range(n)))
        for x, j in zip(r, path):
            yield name, x, p[j]


def classify(a, b):
    if a == b:
        return "equal_in_python"
    if str(a).casefold() == str(b).casefold():
        return "case_or_type"
    if (
        isinstance(a, list)
        and isinstance(b, list)
        and sorted(map(key, a)) == sorted(map(key, b))
    ):
        return "array_order"
    if type(a) != type(b):
        return "other_type"
    if isinstance(a, str):
        clean = lambda x: re.sub(r"[\W_]+", "", x).casefold()
        return "punctuation" if clean(a) == clean(b) else "other_string"
    return type(a).__name__


def inspect(calls, case):
    records = defaultdict(Counter)
    kinds = set()
    schemas = {z["name"]: z["parameters"] for z in case.tools}
    for name, ref, pred in align(calls, case.calls):
        s = schemas[name]
        for field, kind in diff(ref, pred):
            kinds.add(kind)
            rec = records[kind]
            rec["n"] += 1
            attrs = s["properties"].get(field)
            if attrs is None:
                rec["outside_schema"] += 1
                continue
            if field in s.get("required", []):
                rec["required"] += 1
            else:
                rec["optional"] += 1
            if kind == "value":
                rec[classify(ref[field], pred[field])] += 1
            value = (ref if kind == "absent" else pred)[field]
            if "default" in attrs:
                rec["declared"] += 1
                if key(attrs["default"]) == key(value):
                    rec["exact_default"] += 1
                if str(attrs["default"]).casefold() == str(value).casefold():
                    rec["text_default"] += 1
            if value in (None, [], "", {}):
                rec["empty"] += 1
            if str(value).casefold() in str(case.messages[-1]["content"]).casefold():
                rec["substring"] += 1
            if kind == "added" and list(pred)[-1] == field:
                rec["last"] += 1
            if kind == "added" and len(pred) > 1:
                rec["after_another"] += 1
    assert kinds
    return "+".join(sorted(kinds)), records


def run(name, device, panel="xdev", positive_only=False):
    _, handler = resources()
    path = probe_path(name, panel, device)
    recs = {r["uid"]: r for r in map(json.loads, path.read_text().splitlines())}
    data = cases(panel)
    if positive_only:
        data = [c for c in data if c.calls]
    assert all(c.uid in recs for c in data)
    bytype = defaultdict(Counter)
    tally = Counter()
    state = Counter()
    exact = Counter()
    for c in data:
        r = recs[c.uid]
        state[outcome(c, r)] += 1
        if r["status"] != "args":
            continue
        labels, z = inspect(handler._extract_tool_calls(r["response"]), c)
        tally[labels] += 1
        for k, v in z.items():
            bytype[k].update(v)
        if labels == "added":
            v = z["added"]
            for a, n in v.items():
                if n == v["n"]:
                    exact[a] += 1
    return dict(
        n=len(data),
        raw_sha256=digest(path),
        status=state,
        errors=tally,
        only_added_all=exact,
        fields=dict(bytype),
    )


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("names", nargs="+")
    p.add_argument("--device", default="cuda")
    p.add_argument("--positive", action="store_true")
    a = p.parse_args()
    for name in a.names:
        x = run(name, a.device, positive_only=a.positive)
        print(name, x, flush=True)
        if not a.positive:
            save(OUT / f"arg-diagnosis-{a.device}-{name}.json", x)
