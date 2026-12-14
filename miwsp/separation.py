"""Verify fixtures and record provenance without querying any model.

Hash rendered histories in addition to task IDs. A session's expected
trajectory is only a static overlap check. It is never fed to a live model.
"""

from collections import Counter
from dataclasses import asdict
import hashlib
import json
from .common import OUT, save
from . import plain
from .confirm import PANELS, N, confirmation
from .sessions import specification, identity
from .free import cases
from .guards import data
from .stimuli import resources, panel
from .read_shift import prompts
from wsp.generate import canonical
from wsp.independent import PASSAGES
from wsp.synthetic import prior
from wsp.probe import PREFIX


def sha(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def check_call(tools, call):
    options = [t for t in tools if t["name"] == call["name"]]
    assert len(options) == 1
    p = options[0]["parameters"]
    args = call["arguments"]
    assert set(p.get("required", [])) <= args.keys() <= p["properties"].keys()
    types = {"string": str, "integer": int, "boolean": bool}
    for k, v in args.items():
        ty = p["properties"][k]["type"]
        assert type(v) == types[ty]


def bundles(split):
    if split == "source":
        from .joined_sources import examples as more

        yield "joined_source", [c for c, text, r in more()]
    from .consent_pair import examples as two

    yield "two_permissions_" + split, list(two(split))
    from .next_task import examples as follow

    yield "follow_" + split, list(follow(split))
    from .purpose import actions

    yield "goal_" + split, list(actions(split))
    from .opaque import task as permute

    for k in (0, 1):
        yield f"opaque{k}_" + split, list(permute(split, k))
    from .param_probe import candidates
    from .role import role, clauses

    yield "role_" + split, list(role(split))
    if split == "source":
        yield "clause_" + split, list(clauses())
        from .literal_neighbors import examples as extra_literals, TYPES

        for name in TYPES:
            yield "neighbor_" + name, list(extra_literals(name))
    yield "param_" + split, list(candidates(split))
    from .blank import examples as empty_tests

    yield "blank_" + split, list(empty_tests(split))
    from .fields import cases as field_cases, pairs

    yield "field_other_" + split, list(field_cases(split))
    for index in range(2):
        yield f"field-{split}-{index}", list(pairs(split, index))
    for task, n in {
        "wait": 3,
        "order": 2,
        "scope": 1,
        "if": 2,
        "unless": 2,
        "rule": 4,
        "fit": 5,
        "cube": 4,
    }.items():
        for j in range(n):
            items, ids, diffs = panel(task, split, j)
            assert len(items) == len(diffs) * 2
            yield f"{task}-{split}-{j}", items
    yield "background_" + split, data(split)
    if split == "dev":
        from .lead_text import rows as lead_variants

        yield "lead_words_dev", list(lead_variants())
        for p in (
            "veto",
            "stress",
            "negate",
            "paraphrase",
            "available",
            "shift",
            "extra",
            "xdev",
            "catalog",
            "cross",
            "pilot",
            "if_dev",
            "prod_dev",
            "polarity_dev",
            "wait_dev",
        ):
            yield p, cases(p)
    else:
        for p in (
            "vary-source",
            "permission-source",
            "lex-source",
            "all-source",
            "catalog-source",
            "shift-source",
        ):
            yield p, prompts(p)


def dataset():
    _, fmt = resources()
    out = {}

    def record(cs, allow_repeat=False):
        sigs = [sha(c.prompt(fmt)) for c in cs]
        ids = set(c.uid for c in cs)
        if not allow_repeat:
            assert len(ids) == len(cs)
        d = dict(
            n=len(cs),
            unique_ids=len(ids),
            unique_prompts=len(set(sigs)),
            unique_tools=len({t["name"] for c in cs for t in c.tools}),
            roles=Counter(len(c.calls) for c in cs),
            data=sha([asdict(c) for c in cs]),
            prompts=sha(sigs),
        )
        return d, set(sigs)

    seen = set()
    previous = set()
    groups = {}
    for split in ("source", "dev"):
        others = set()
        for name, cs in bundles(split):
            r, a = record(cs, True)
            out[name] = r
            others |= a
        groups[split] = dict(
            unique_prompts=len(others), repeated_previous=len(others & seen)
        )
        previous |= others
        seen |= others
    from .endings import TEXT

    added = {
        sha(fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX)
        for q, _ in TEXT
    }
    assert len(added) == len(TEXT) and not seen.intersection(added)
    assert not added & {
        sha(fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX)
        for _, q, _ in PASSAGES
    }
    seen |= added
    previous |= added
    for name, q, a in PASSAGES:
        seen.add(sha(fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX))
    from .background import PLAIN

    background = {
        sha(fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX)
        for q, a in PLAIN
    }
    assert len(background) == len(PLAIN)
    background_metadata = dict(
        n=len(background), sha256=sha(PLAIN), repeats=len(background & seen)
    )
    seen |= background
    previous |= seen
    checked = {}
    for panel_name in PANELS:
        cs = confirmation(panel_name)
        assert len({c.family for c in cs}) == N
        assert len(cs) % N == 0
        for c in cs:
            assert len({t["name"] for t in c.tools}) == len(c.tools)
            for call in c.calls:
                check_call(c.tools, call)
        r, a = record(cs)
        assert not a & seen and len(a) == len(cs)
        checked[panel_name] = r
        seen |= a
    from .fresh import PANELS as SUPPLEMENT

    extra = {}
    xprev, ids = record(cases("xtest"))
    assert not ids & seen
    seen |= ids
    for p in SUPPLEMENT:
        a = cases(p)
        if p.startswith("hold_"):
            for c in a:
                for call in c.calls:
                    check_call(c.tools, call)
        extra[p], ids = record(a)
        assert len(a) == len(ids) and not ids & seen
        seen |= ids
    opened = specification()
    assert len(opened) == N * 10 and len({s.uid for s in opened}) == len(opened)
    session = identity(opened)
    steps = []
    for s in opened:
        for j, (call, val) in enumerate(s.actions):
            c = s.current(j)
            steps.append(asdict(c))
            check_call(c.tools, call)
            assert canonical([call]) == canonical(c.calls)
            s.chat.extend(prior(call, val))
        final = s.current(len(s.actions))
        assert not final.calls
        steps.append(asdict(final))
    from wsp.probe import Case

    stats, a = record([Case(**step) for step in steps])
    assert not a & previous
    stats["overlap_confirmation"] = len(a & seen)
    held, short = record(plain.tasks())
    assert not short & seen and not short & a
    passages = {
        sha(fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX)
        for name, q, answer in plain.PASSAGES
    }
    assert not passages & (seen | a | short)
    assert len(passages) == len(plain.PASSAGES)
    return dict(
        background_plain=background_metadata,
        endings=dict(n=len(TEXT), sha256=sha(TEXT)),
        previous_external=xprev,
        additional=extra,
        panels=checked,
        n=sum(x["n"] for x in checked.values()),
        sessions=dict(sha256=session, n=len(opened), canonical=stats),
        short=held,
        short_answers_sha256=sha(plain.SHORT),
        passage_hash=sha(plain.PASSAGES),
        passages=len(passages),
        prior=out,
        by_split=groups,
        caveat="This tests exact rendered prompts. Shared expression, schema and workflow patterns remain.",
    )


if __name__ == "__main__":
    r = dataset()
    print("One turns", r["n"], {k: v["n"] for k, v in r["panels"].items()})
    print("Sessions", r["sessions"]["n"], r["sessions"]["canonical"])
    print("Source", r["by_split"])
    if (OUT / "LOCK.json").exists():
        assert json.loads((OUT / "separation.json").read_text()) == json.loads(
            json.dumps(r)
        )
    else:
        save(OUT / "separation.json", r)
