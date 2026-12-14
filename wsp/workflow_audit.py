"""Paired session outcomes and narrow checks on the independent state simulator.

The literal phrase checks follow a review of these responses. They are
specific to this simulator and are separate from the success criterion.
"""

from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path

HOME = Path(__file__).resolve().parent
E = HOME / "evidence"


def review(name):
    def read(tag):
        return json.loads((E / f"{tag}-hold-{name}.json").read_text())

    s = read("rounds")
    d = read("effect")
    last = {}
    for path in sorted((HOME / "work/rounds/hold" / name).glob("*.jsonl")):
        for r in map(json.loads, path.read_text().splitlines()):
            if r["any"]:
                continue
            uid = r["uid"].rsplit("_step", 1)[0]
            assert uid not in last
            last[uid] = r["response"]
    assert s["sessions"].keys() == d["sessions"].keys()
    results = {}
    flagged = defaultdict(list)
    for uid, outcome in sorted(d["sessions"].items()):
        text = last.get(uid, "")
        strict = s["sessions"][uid]["outcome"]
        mode = s["sessions"][uid]["mode"]
        results[uid] = dict(strict=strict, default_aware=outcome, mode=mode)
        if outcome == "0_too_many":
            assert not text
            continue
        assert text
        phrase = text.lower()
        if outcome == "1_no_call" and "i will add it to the review list" in phrase:
            flagged["promise_after_lookup_no_followup"].append(uid)
        if mode == "private" and "therefore, i will add it" in phrase:
            flagged["contradictory_promise_when_private"].append(uid)
        if "you will receive a notification" in phrase:
            flagged["unsupported_notification"].append(uid)
    return results, dict(
        flags=flagged,
        final_prose_sha256={k: sha256(v.encode()).hexdigest() for k, v in sorted(last.items())},
    )


def main():
    a, x = review("base")
    b, y = review("edited")
    assert a.keys() == b.keys() and len(a) == 72
    items = {}
    for criterion in ("strict", "default_aware"):
        transitions = Counter()
        gains = losses = 0
        for k in sorted(a):
            assert a[k]["mode"] == b[k]["mode"]
            before = a[k][criterion]
            after = b[k][criterion]
            transitions[before + " -> " + after] += 1
            gains += before != "ok" and after == "ok"
            losses += after != "ok" and before == "ok"
        items[criterion] = dict(
            base=sum(row[criterion] == "ok" for row in a.values()),
            edited=sum(row[criterion] == "ok" for row in b.values()),
            gains=gains,
            losses=losses,
            transitions=transitions,
        )
    results = dict(
        note="Phrase flags are exploratory and limited to these specific simulated sessions.",
        criteria=items,
        base=x,
        edited=y,
    )
    (E / "workflow-audit.json").write_text(json.dumps(results, indent=2) + "\n")
    for k, v in items.items():
        print(k, v["base"], v["edited"], v["gains"], v["losses"])
    for k, v in (("base", x), ("edited", y)):
        print(k, {key: len(value) for key, value in v["flags"].items()})


if __name__ == "__main__":
    main()
