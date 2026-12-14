"""Post-freeze paired BFCL analysis. Never reads a benchmark example or answer file.

The upstream scorer remains the sole source of correctness. Read only summary
counts, failure IDs, error tags and model completions from the two evaluated runs.
"""

import argparse
import csv
import json
from collections import Counter
from functools import lru_cache

from .evaluate import ROOT, WORK, LOCK, hash_file
from .formats import bare_call
from .paired import summarize

REPORTS = ROOT / "wsp/evidence"
MODEL = "Qwen_Qwen3-1.7B-FC"


def categories():
    from bfcl_eval.constants.category_mapping import (
        SINGLE_TURN_CATEGORY,
        MULTI_TURN_CATEGORY,
        MEMORY_CATEGORY,
    )

    return dict(single=SINGLE_TURN_CATEGORY, multi=MULTI_TURN_CATEGORY, memory=MEMORY_CATEGORY)


def only(path, filename):
    (one,) = path.rglob(filename)
    return one


def contents(path):
    with path.open() as f:
        for s in f:
            if s.strip():
                yield json.loads(s)


def error_tag(row):
    if "error_type" in row:
        return str(row["error_type"])
    err = row.get("error", {})
    return str(err["error_type"]) if isinstance(err, dict) and "error_type" in err else "unknown"


def load_run(home, cat):
    path = only(home / "score" / MODEL, f"BFCL_v4_{cat}_score.json")
    iterator = contents(path)
    count = next(iterator)
    # Do not retain the upstream error records, which can include answer keys.
    tags = [(r["id"], error_tag(r)) for r in iterator]
    errors = dict(tags)
    path = only(home / "result" / MODEL, f"BFCL_v4_{cat}_result.json")
    data = list(contents(path))
    rows = {r["id"]: r for r in data}
    if (
        len(rows) != len(data)
        or len(rows) != count["total_count"]
        or len(tags) != len(errors)
        or len(errors) != len(rows) - count["correct_count"]
        or not errors.keys() <= rows.keys()
        or any("traceback" in r for r in data)
    ):
        raise RuntimeError(f"Official count or coverage mismatch: {home} {cat}")
    return rows, errors


@lru_cache(None)
def decoder():
    from .probe import formatter

    return formatter()


def parsed(text):
    from bfcl_eval.utils import is_empty_output
    from bfcl_eval.constants.enums import ReturnFormat

    try:
        raw = decoder().decode_ast(text, ReturnFormat.PYTHON, False)
        calls = [] if is_empty_output(raw) else raw
    except (ValueError, TypeError, KeyError, AttributeError):
        calls = []
    tags = (text.count("<tool_call>"), text.count("</tool_call>"))
    if tags != (len(calls), len(calls)):
        state = "partial" if calls else "marker_without_call"
    elif calls:
        state = "call"
    elif bare_call(text):
        state = "untagged_json"
    elif not text.strip():
        state = "empty"
    else:
        state = "text"
    return state, calls


def canonical_args(calls):
    """Multiset of (function, field/value pairs) with typed JSON values."""
    rows = []
    for call in calls:
        ((name, arguments),) = call.items()
        fields = frozenset(
            (k, json.dumps(v, sort_keys=True, ensure_ascii=False)) for k, v in arguments.items()
        )
        rows.append((name, fields))
    return rows


def contains_all(small, large):
    """Allow repeated function names and different order in paired calls."""
    # An augmenting path pairs every smaller argument set with a different
    # superset in the larger response. This is an audit, never a scoring rule.
    candidates = [
        [i for i, (fun, args) in enumerate(large) if f == fun and fields <= args]
        for f, fields in small
    ]
    assigned = {}

    def attach(left, visited):
        for right in candidates[left]:
            if right in visited:
                continue
            visited.add(right)
            if right not in assigned or attach(assigned[right], visited):
                assigned[right] = left
                return True
        return False

    return all(attach(j, set()) for j in range(len(small)))


def arguments_changed(ac, bc):
    a, b = canonical_args(ac), canonical_args(bc)
    if a == b:
        return "same_calls"
    if Counter(a) == Counter(b):
        return "reordered_calls"
    if contains_all(b, a):
        return "removed_arguments_only"
    if contains_all(a, b):
        return "added_arguments_only"

    def keys(items):
        return Counter((name, frozenset(k for k, v in fields)) for name, fields in items)

    if keys(a) == keys(b):
        return "changed_values_only"
    return "changed_keys_or_mixed"


def route(a, b):
    x, y = a["result"], b["result"]
    xa, ac = parsed(x)
    yb, bc = parsed(y)
    if not (ac and bc) or xa != "call" or yb != "call":
        why = f"{xa}_to_{yb}"
    elif len(ac) != len(bc):
        why = "more_calls" if len(bc) > len(ac) else "fewer_calls"
    elif Counter(next(iter(c)) for c in ac) != Counter(next(iter(c)) for c in bc):
        why = "different_names"
    else:
        why = arguments_changed(ac, bc)
    flags = {}
    for tag, row, st, calls in [("base", a, xa, ac), ("edit", b, yb, bc)]:
        flags[tag + "_parse"] = st
        flags[tag + "_calls"] = len(calls)
        sizes = [len(next(iter(c.values()))) for c in calls]
        flags[tag + "_args"] = sum(sizes)
        flags[tag + "_empty_arg_objects"] = sizes.count(0)
        flags[tag + "_first"] = row["result"].startswith("<tool_call>")
        flags[tag + "_truncated"] = row.get("truncated", False)
        flags[tag + "_output_tokens"] = row["output_token_count"]
    return dict(transition=why, **flags)


def group_key(cat, uid):
    # The format of live IDs is documented in bfcl_eval.utils.sort_key.
    rest = uid.removeprefix(cat + "_").split("-")
    if cat.startswith("live_") and len(rest) == 3:
        return f"{cat}_doc_{rest[1]}"
    if cat.startswith("memory_") and len(rest) >= 2:
        return f"{cat}_scenario_{rest[1]}"
    return uid


def collect(root1, root2, cs, manifest):
    obs = []
    for group, cats in cs.items():
        for cat in cats:
            x, ex = load_run(root1, cat)
            y, ey = load_run(root2, cat)
            if x.keys() != y.keys() or (group == "single" and set(x) != set(manifest[cat])):
                raise RuntimeError(f"Different ID sets, {cat}")
            for uid in sorted(x):
                a, b = x[uid], y[uid]
                r = dict(
                    id=uid,
                    category=cat,
                    group=group,
                    cluster=group_key(cat, uid),
                    base=int(uid not in ex),
                    edit=int(uid not in ey),
                    base_error=ex.get(uid, ""),
                    edit_error=ey.get(uid, ""),
                    text_changed=a["result"] != b["result"],
                )
                if group == "single":
                    if a["input_token_count"] != b["input_token_count"]:
                        raise ValueError(f"Prompt length mismatch: {uid}")
                    r.update(route(a, b))
                    if cat in ("irrelevance", "live_irrelevance", "live_relevance"):
                        for label in ("base", "edit"):
                            if r[label] != (bool(r[label + "_calls"]) == (cat == "live_relevance")):
                                raise RuntimeError(f"Parser / scorer disagreement: {cat} {label}")
                obs.append(r)
    return obs


def aggregate(rows):
    s = summarize(rows)
    s["changed_responses"] = sum(r["text_changed"] for r in rows)
    for label in ("base", "edit"):
        tag = label + "_error"
        s[tag] = dict(Counter(r[tag] for r in rows if r[tag]))
    if all(r["group"] == "single" for r in rows):
        for label in ("base", "edit"):
            s[label + "_format"] = dict(Counter(r[label + "_parse"] for r in rows))
            for k in ("truncated", "first", "output_tokens", "calls", "args", "empty_arg_objects"):
                s[label + "_" + k] = sum(r[label + "_" + k] for r in rows)
            s[label + "_with_call"] = sum(r[label + "_calls"] > 0 for r in rows)
            s[label + "_clean_abstain"] = sum(
                r[label + "_parse"] == "text" and not r[label + "_truncated"] for r in rows
            )
            s[label + "_correct_clean"] = sum(
                r[label] and not r[label + "_truncated"] and r[label + "_parse"] in ("text", "call")
                for r in rows
            )
        s["all_transitions"] = dict(Counter(r["transition"] for r in rows))
        for g, sign in [("won", 1), ("lost", -1)]:
            use = [r for r in rows if r["edit"] - r["base"] == sign]
            s[g + "_by_transition"] = dict(Counter(r["transition"] for r in use))
            key = "base_error" if sign == 1 else "edit_error"
            s[g + "_by_error"] = dict(Counter(r[key] for r in use))
    return s


def components(table):
    """Reproduce the fully observed components in eval_runner_helper.

    Do not impute zeros for web search, which the local protocol excludes.
    The weights below are the contributions in the checked-in version only.
    """
    from bfcl_eval.eval_checker.eval_runner_helper import (
        calculate_unweighted_accuracy as mean,
        calculate_weighted_accuracy as pooled,
    )

    def parts(which):
        a = {
            cat: dict(
                accuracy=t[which] / t["n"], display_accuracy=t[which] / t["n"], total_count=t["n"]
            )
            for cat, t in table.items()
        }
        simple = mean([a["simple_" + lang] for lang in ["python", "java", "javascript"]])
        v = {
            "non_live_ast": mean([simple, a["multiple"], a["parallel"], a["parallel_multiple"]]),
            "live_ast": pooled(
                [a["live_" + s] for s in ("simple", "multiple", "parallel", "parallel_multiple")]
            ),
            "irrelevance_mean": mean([a["irrelevance"], a["live_irrelevance"]]),
            "live_relevance": a["live_relevance"],
        }
        for family in ("multi", "memory"):
            cats = categories()[family]
            if set(cats) <= a.keys():
                v[family] = mean([a[c] for c in cats])
        return {k: 100 * d["accuracy"] for k, d in v.items()}

    weights = dict(
        non_live_ast=0.1,
        live_ast=0.1,
        irrelevance_mean=0.1,
        live_relevance=0.0,
        multi=0.3,
        memory=0.2,
    )
    x, y = parts("base"), parts("edit")
    return {
        name: dict(
            base_pct=x[name],
            edit_pct=y[name],
            delta_pp=y[name] - x[name],
            weight=weights[name],
            contribution_pp=weights[name] * (y[name] - x[name]),
        )
        for name in x
    }


def analyze(base, edit, scope):
    if not LOCK.is_file():
        raise RuntimeError("Study has not been frozen")
    folder = "subset" if scope == "subset" else "full"
    home, other = [WORK / tag / "outputs" / folder for tag in (base, edit)]
    manifests = (
        [ROOT / "config/test_case_ids.json"] * 2
        if folder == "subset"
        else [r / "single_ids.json" for r in (home, other)]
    )
    configs = [json.loads((r / "run_config.json").read_text()) for r in (home, other)]
    if configs[0] != configs[1] or any(
        hash_file(m) != configs[0]["manifest_sha256"] for m in manifests
    ):
        raise ValueError("Inference setup or sample mismatch")
    fixed = ROOT / "outputs" / ("full" if folder == "full" else "") / "run_config.json"
    expected = json.loads((REPORTS / "inference.json").read_text())[folder]
    if expected != configs[0] or (fixed.exists() and json.loads(fixed.read_text()) != expected):
        raise ValueError("Baseline inference settings do not match")
    manifest = json.loads(manifests[0].read_text())
    cs = categories()
    if scope != "full":
        cs = {"single": list(manifest)}
    elif set(manifest) != set(cs["single"]):
        raise ValueError("Incomplete single-turn coverage")
    obs = collect(home, other, cs, manifest)
    totals = {}
    groups = {
        **cs,
        "AST": [c for c in cs["single"] if not c.endswith("relevance")],
        "irrelevant": [c for c in cs["single"] if c.endswith("irrelevance")],
        "live": [c for c in cs["single"] if c.startswith("live_")],
        "non_live": [c for c in cs["single"] if not c.startswith("live_")],
    }
    if scope == "full":
        groups["local"] = sum(cs.values(), [])
    for k, cats in groups.items():
        if cats:
            totals[k] = aggregate([r for r in obs if r["category"] in cats])
    table = {
        cat: aggregate([r for r in obs if r["category"] == cat]) for cat in sum(cs.values(), [])
    }
    label = f"bfcl-{scope}-{base}-vs-{edit}"
    out = REPORTS / (label + ".json")
    submetrics = components(table) if scope != "subset" else {}
    out.write_text(
        json.dumps(
            dict(
                protocol=configs[0], groups=totals, categories=table, measured_components=submetrics
            ),
            indent=2,
            ensure_ascii=False,
        )
        + "\n"
    )
    with out.with_suffix(".csv").open("w") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(obs[0].keys()))
        writer.writeheader()
        writer.writerows(obs)
    for cat, row in {**table, **totals}.items():
        print(
            f"{cat:28s} {row['base']:4} -> {row['edit']:4}/{row['n']:4} "
            f"{row['delta_pp']:+6.2f} pp   +{row['gains']} -{row['losses']}"
        )
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scope", choices=["single", "subset", "full"])
    ap.add_argument("--base", default="base")
    ap.add_argument("--edit", default="edited")
    args = ap.parse_args()
    analyze(args.base, args.edit, args.scope)
