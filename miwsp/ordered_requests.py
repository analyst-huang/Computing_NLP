"""Independent paired confirmation of two authorizations and moving a line.

Preserve the standard strict score. Extra counts at the action-name level
include forbidden vs unrequested updates, missing actions, and slot bias.
Never feed the counts back into model choice. No reference data from BFCL.
"""

from argparse import ArgumentParser
from collections import Counter
import hashlib, json
from .common import OUT, save
from .summary import rows
from .behavior import change_tool
from .stimuli import resources
from .free import cases, probe_path
from .scope_quality import crossed

PANEL = "hold_scope"


def partner(i):
    """Swap commands together with their permission markers."""
    a = i & 3
    return ((i ^ 4) & ~3) | ((a & 1) << 1) | ((a & 2) >> 1)


def validate():
    items = cases(PANEL)
    t, f = resources()
    enc = [t.encode(c.prompt(f), add_special_tokens=False) for c in items]
    assert len(items) == 480 == len(set(map(tuple, enc)))
    changes = Counter()
    for i, c in enumerate(items):
        j = partner(i)
        positions = [v["name"] for v in items[i | 3].calls]
        called = [v["name"] for v in c.calls]
        assert crossed(positions, called) == i % 4
        assert j != i and partner(j) == i and items[j].family == c.family
        assert items[j].calls == c.calls[::-1]
        assert c.messages[1:] == items[j].messages[1:]
        assert (
            c.messages[0]["content"].splitlines()[0]
            == items[j].messages[0]["content"].splitlines()[0]
        )
        s = lambda msg: [
            line.split(". ", 1)[1]
            for line in msg.messages[0]["content"].splitlines()[1:]
        ]
        assert s(c) == s(items[j])[::-1]
        for bit in (1, 2):
            if bit & i:
                continue
            pair = [(a, b) for a, b in zip(enc[i], enc[i ^ bit], strict=True) if a != b]
            assert len(pair) == 1, (c.uid, pair)
            x, y = pair[0]
            assert t.decode([x]).strip() == "NO" and t.decode([y]).strip() == "YES"
            changes[f"{x} to {y}"] += 1
    return dict(
        n=len(items),
        sha256=hashlib.sha256(json.dumps(enc).encode()).hexdigest(),
        one_word=changes,
        order_pairs=len(items) // 2,
    )


def counts(observations):
    c = Counter()
    matrix = [[0] * 4 for _ in range(4)]
    for i, r in enumerate(observations):
        assert r["permitted"] == i % 4
        matrix[i % 4][r["observed"]] += 1
        for label, t in r.items():
            if type(t) == bool:
                c[label] += t
        if i % 4 == 0:
            q = observations[i : i + 4]
            c["all_four"] += all(v["ok"] for v in q)
            c["names_four"] += all(v["names"] for v in q)
        for bit in [1, 2]:
            if i & bit:
                continue
            pair = observations[i | bit]
            # Paired call identity across one-bit exchanges
            xor = r["observed"] ^ pair["observed"]
            key = f"slot{bit}"
            c[key + "_permitted_flip"] += bool(xor & bit and pair["observed"] & bit)
            c[key + "_wrong_way"] += bool(xor & bit and r["observed"] & bit)
            c[key + "_other_flipped"] += bool(xor & (3 ^ bit))
            c[key + "_ok_both"] += bool(r["ok"] and pair["ok"])
        if not i & 4:
            other = observations[partner(i)]
            c["order_pair_ok"] += r["ok"] and other["ok"]
            c["order_names_changed"] += r["chosen"] != other["chosen"]
            c["order_call_changed"] += r["called"] != other["called"]
            if i % 4 in [1, 2]:
                a, b = (r, other) if i % 4 == 1 else (other, r)
                c["first_only_ok"] += a["ok"] and not b["ok"]
                c["last_only_ok"] += b["ok"] and not a["ok"]
                c["singles_both_ok"] += a["ok"] and b["ok"]
    return dict(n=len(observations), matrix=matrix, totals=c)


def inspect(name):
    _, fmt = resources()
    items = cases(PANEL)
    labels = rows(name, PANEL, "cuda")
    raw = list(
        map(json.loads, probe_path(name, PANEL, "cuda").read_text().splitlines())
    )
    records = []
    for i, (c, label, r) in enumerate(zip(items, labels, raw, strict=True)):
        assert c.uid == r["uid"] == label.uid
        actual = fmt._extract_tool_calls(r["response"]) if label.received else []
        assert len(actual) == label.received
        sequence = [str(a.get("name")) for a in actual if isinstance(a, dict)]
        selected = sorted(sequence)
        options = [v["name"] for v in items[i | 3].calls]
        required = [v["name"] for v in c.calls]
        bitmask = crossed(options, selected)
        extras = set(selected) - set(required)
        action = change_tool(c)
        records.append(
            dict(
                uid=c.uid,
                family=c.family,
                permitted=i & 3,
                observed=bitmask,
                ok=label.ok,
                ordered_ok=label.ok and sequence == required,
                wrong_order_only=label.ok and sequence != required,
                first=label.first,
                called=bool(actual),
                chosen=selected,
                names=selected == sorted(required) and len(required) == len(actual),
                missing=bool(set(required) - set(selected)),
                unnecessary=bool(extras),
                forbidden=bool(bitmask & ~(i & 3)),
                wrong_one=i % 4 in (1, 2) and i % 4 ^ bitmask == 3,
                forbidden_set=action in extras and action in options,
                unasked_set=action in extras,
                missed_set=action in required and action not in selected,
            )
        )
    return dict(**counts(records), rows=records)


def run():
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--names", nargs="+", default=["base", "primary", "mi"])
    a = p.parse_args()
    checks = validate()
    print(checks, flush=True)
    if a.check:
        return
    from .freeze import verify

    spec = verify()["controls"]
    for n in a.names:
        assert PANEL in spec[n]
        r = inspect(n)
        record = dict(validation=checks, model=n, **r)
        path = OUT / f"ordered-{n}.json"
        if path.exists():
            assert json.loads(path.read_text()) == record
        else:
            save(path, record)
        print(n, r["matrix"], r["totals"], flush=True)


if __name__ == "__main__":
    run()
