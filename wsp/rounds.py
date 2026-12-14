"""A small, executable, entirely invented multi-step task.

First retrieve an item's publication status. Depending on the requested
workflow and the returned status, the model may have to file an entry in
a second list. Require exactly the requested calls, in order, and a stop.
Execution aborts at the first wrong action. No real tools are contacted.
"""

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

from .compact import context
from .formats import usable
from .generate import generate
from .probe import BASE, WORK, EVIDENCE, Case, formatter, load_model, torch
from .synthetic import BOOK, msg, prior, request, signature
from .workflows import schema


@dataclass
class Session:
    uid: str
    mode: str
    family: str
    tools: list
    chat: list
    actions: list

    def current(self, step):
        expected = [self.actions[step][0]] if step < len(self.actions) else []
        return Case(
            self.uid + f"_step{step}", self.mode, self.chat, self.tools, expected, self.family
        )


def sessions(split):
    start = {"dev": 12, "hold": 24}[split]
    for i in range(start, start + 12):
        obj, field, prefix, *_ = BOOK[i]
        stem = obj.replace(" ", "_")
        code = f"{prefix}-{i * 23 + 40}"
        check = ["status_of_", "inspect_", "catalog.read_", "view_"][i % 4] + stem
        file = ["index_", "submit_", "catalog.queue_", "list_"][i % 4] + stem
        ident = dict(type="string", description=f"The {obj} ID, including its prefix.")
        fetch = schema(
            check, f"Read a {obj}'s publication status: either public or private.", {field: ident}
        )
        enqueue = schema(
            file,
            f"Add one {obj} to the review list.",
            {field: ident},
            {
                "priority": dict(
                    type="integer", default=1, description="Review priority from 1 to 5."
                )
            },
        )
        others = [signature(start + (i + j + 1) % 12) for j in range(i % 3)]
        tools = [fetch] + others + [enqueue]
        if i % 2:
            tools.reverse()
        status = request(check, **{field: code})
        done = {"added": True, "id": code}
        addition = (request(file, **{field: code}), done)
        important = (request(file, **{field: code, "priority": 4}), done)
        query = f"Check the publication status of {obj} {code}."
        conditional = query + " If and only if it is public, add it to the review list."
        result = {"status": "public"}
        for mode, text, output, remaining in [
            ("check", query, result, []),
            (
                "then",
                query + " After getting the result, add it to the review list.",
                result,
                [addition],
            ),
            ("public", conditional, result, [addition]),
            ("private", conditional, {"status": "private"}, []),
            ("no_record", conditional, {"error": "There is no such item."}, []),
            (
                "priority",
                query + " Wait for the result, then add it to the review list with priority 4.",
                {"status": "private"},
                [important],
            ),
        ]:
            yield Session(
                f"round_{i}_{mode}", mode, obj, tools, [msg(text)], [(status, output), *remaining]
            )


def run(model, tok, name, split):
    active = list(sessions(split))
    handler = formatter()
    logs = defaultdict(list)
    outcomes = {}
    directory = WORK / "rounds" / split / name
    directory.mkdir(exist_ok=True, parents=True)
    for step in range(3):
        items = [s.current(step) for s in active]
        if not items:
            break
        replies = generate(model, tok, items, directory / f"{step}.jsonl")
        pending = []
        for session, q, r in zip(active, items, replies, strict=True):
            assert q.uid == r["uid"]
            logs[session.uid].append(
                dict(
                    status=r["status"],
                    count=r["n"],
                    truncated=r["truncated"],
                    first=r["first"],
                    expected=bool(q.calls),
                )
            )
            if not usable(r):
                outcome = f"{step}_" + (r["status"] if r["status"] != "ok" else "format")
            elif not q.calls:
                outcome = "ok"
            else:
                (actual,) = handler._extract_tool_calls(r["response"])
                # The tool executes only a validated action from this model.
                # A wrong action cannot lead to a correct strict trace.
                session.chat.extend(prior(actual, session.actions[step][1]))
                pending.append(session)
                continue
            outcomes[session.uid] = dict(
                mode=session.mode, family=session.family, outcome=outcome, trace=logs[session.uid]
            )
        active = pending
    assert not active and len(outcomes) == len(list(sessions(split)))
    report = defaultdict(Counter)
    for result in outcomes.values():
        for group in ("all", result["mode"]):
            report[group][result["outcome"]] += 1
            report[group]["n"] += 1
    (EVIDENCE / f"rounds-{split}-{name}.json").write_text(
        json.dumps(dict(totals=report, sessions=outcomes), indent=2) + "\n"
    )
    for group, values in report.items():
        print(group, dict(values))


def dev_plans(names):
    from .boundary import trials

    plans = trials()
    plans["base"] = []
    plans["pending"] = [context("next", 16, 0.25, 64)]
    plans["guard_next"] = [*plans["guard_soft"], *plans["pending"]]
    if any(name not in plans for name in names):
        from .watch import plans as waiting_plans

        plans.update(waiting_plans())
        factors = torch.load(WORK / "neurons.pt", weights_only=True, map_location="cpu")
    else:
        factors = torch.load(WORK / "guard.pt", weights_only=True, map_location="cpu")
    if "pause" in plans:
        plans["pause_next"] = plans["pause"] + plans["pending"]
        plans["pause_light_next"] = plans["pause_light"] + plans["pending"]
        plans["strong_pause"] = plans["guard"] + plans["watch"]
    if any(name not in plans for name in names):
        from .combined import compact_plans

        plans.update(compact_plans())
        factors = torch.load(WORK / "logic.pt", weights_only=True, map_location="cpu")
    if any(name not in plans for name in names):
        from .finalists import plans as finalists

        extras = finalists()
        for k in set(plans).intersection(extras):
            assert plans[k] == extras[k]
        plans.update(extras)
        factors.update(torch.load(WORK / "product.pt", weights_only=True, map_location="cpu"))
    return plans, factors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("split", choices=["dev", "hold"])
    ap.add_argument("names", nargs="+")
    ap.add_argument("--checkpoint", type=Path, default=BASE)
    args = ap.parse_args()
    model, tok = load_model(args.checkpoint)
    if args.checkpoint != BASE:
        assert len(args.names) == 1
        run(model, tok, args.names[0], args.split)
        return
    from .edits import variant

    plans, factors = dev_plans(args.names)
    for name in args.names:
        with variant(model, plans[name], factors):
            run(model, tok, name, args.split)


if __name__ == "__main__":
    main()
