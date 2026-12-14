"""A second success criterion for the invented review-list workflow only.

A default supplied explicitly and a default omitted have the same effect
here. Preserve the original path until it diverges, then really run the
remaining steps for the new paths. This never affects a benchmark score.
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from .formats import usable
from .generate import generate
from .probe import BASE, EVIDENCE, WORK, formatter, load_model
from .rounds import sessions
from .synthetic import prior


def same_action(expected, actual, tools):
    if len(expected) != 1 or len(actual) != 1:
        return False
    a, b = expected[0], actual[0]
    if a["name"] != b["name"]:
        return False
    (info,) = [t["parameters"] for t in tools if t["name"] == a["name"]]
    defaults = {k: p["default"] for k, p in info["properties"].items() if "default" in p}

    def canonical(call):
        return json.dumps({**defaults, **call["arguments"]}, sort_keys=True)

    return canonical(a) == canonical(b)


def play(model, tok, split, name):
    directory = WORK / "rounds" / split / name
    observed = {}
    for filename in ("0.jsonl", "1.jsonl", "2.jsonl"):
        path = directory / filename
        if path.exists():
            for r in map(json.loads, path.read_text().splitlines()):
                assert r["uid"] not in observed
                observed[r["uid"]] = r
    strict = json.loads((EVIDENCE / f"rounds-{split}-{name}.json").read_text())["sessions"]
    active = list(sessions(split))
    handler = formatter()
    branched = set()
    summary = defaultdict(Counter)
    tracking = {}
    for step in range(3):
        items = [s.current(step) for s in active]
        new = [case for case, s in zip(items, active) if s.uid in branched]
        if new:
            continuation = generate(model, tok, new, directory / f"defaults-{step}.jsonl")
            for r in continuation:
                assert r["uid"] not in observed
                observed[r["uid"]] = r
        pending = []
        for session, q in zip(active, items, strict=True):
            r = observed[q.uid]
            calls = handler._extract_tool_calls(r["response"])
            if (
                r["status"] == "args"
                and not r["truncated"]
                and same_action(q.calls, calls, q.tools)
            ):
                branched.add(session.uid)
            elif not usable(r):
                outcome = f"{step}_" + (r["status"] if r["status"] != "ok" else "format")
                tracking[session.uid] = outcome
                continue
            elif not q.calls:
                tracking[session.uid] = "ok"
                continue
            (action,) = calls
            session.chat.extend(prior(action, session.actions[step][1]))
            pending.append(session)
        active = pending
    assert not active and set(tracking) == set(strict)
    for uid, state in tracking.items():
        row = strict[uid]
        if uid not in branched:
            assert row["outcome"] == state
        for group in ("all", row["mode"]):
            out = summary[group]
            out["n"] += 1
            out["strict"] += int(row["outcome"] == "ok")
            out["same_effect"] += int(state == "ok")
            out["continued_after_default"] += int(uid in branched)
    (EVIDENCE / f"effect-{split}-{name}.json").write_text(
        json.dumps(dict(totals=summary, sessions=tracking), indent=2) + "\n"
    )
    print(split, name, dict(summary["all"]), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", choices=["dev", "hold"])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--checkpoint", type=Path, default=BASE)
    args = ap.parse_args()
    model, tok = load_model(args.checkpoint)
    if args.checkpoint != BASE:
        assert len(args.names) == 1
        play(model, tok, args.split, args.names[0])
        return
    if args.names == ["base"]:
        play(model, tok, args.split, "base")
        return
    from .edits import variant
    from .rounds import dev_plans

    plans, bank = dev_plans(args.names)
    for name in args.names:
        with variant(model, plans[name], bank):
            play(model, tok, args.split, name)


if __name__ == "__main__":
    main()
