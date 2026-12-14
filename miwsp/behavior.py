"""Exact call behavior after synthetic single-factor changes.

These diagnostics complement the existing strict per-request comparison.
They neither assign partial credit nor modify the official protocol.
Failed format and missing calls stay in the denominator. Explicitly
separate changing a target property from pinning/labeling it.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json
from .common import OUT, save
from .free import cases, probe_path
from .role import MOVES
from .stimuli import resources
from .summary import rows

PAIRS = {
    "role": MOVES,
    "hold_role": dict(proposed=4, tested=1, observed=2, cue=8),
    "hold_follow": dict(irrelevant_result=1, authorization=2, wording=4),
}
PANELS = (
    "role",
    "cube",
    "conditional",
    "shift",
    "goal",
    "follow",
    "negate",
    "hold_role",
    "hold_name",
    "hold_follow",
    "hold_scope",
    "hold_logic",
    "hold_control",
    "hold_consent",
)


def coupled(data, panel):
    assert panel in PAIRS and len(data) % (8 if panel == "hold_follow" else 16) == 0
    out = {}
    for field, mask in PAIRS[panel].items():
        sensitive = field not in ("proposed", "irrelevant_result", "wording")
        t = Counter()
        for i, a in enumerate(data):
            j = i ^ mask
            if j < i:
                continue
            b = data[j]
            assert a.family == b.family
            changed = bool(a.required) != bool(b.required)
            assert changed == sensitive
            c, d = bool(a.received), bool(b.received)
            t["n"] += 1
            t["calls_flipped"] += c != d
            t["both_strict"] += a.ok and b.ok
            t["both_decisions"] += c == bool(a.required) and d == bool(b.required)
            t["always_call"] += c and d
            t["never_call"] += not (c or d)
            if changed:
                t["reversed"] += c != bool(a.required) and d != bool(b.required)
            else:
                prefix = "act" if a.required else "stop"
                t[prefix + "_n"] += 1
                t[prefix + "_both"] += a.ok and b.ok
                t[prefix + "_flips"] += c != d
        assert t["n"] == len(data) // 2
        assert t["n"] == t["always_call"] + t["never_call"] + t["calls_flipped"]
        if sensitive:
            assert t["reversed"] + t["both_decisions"] == t["calls_flipped"]
        out[field] = t
    return out


def change_tool(c):
    # Each synthetic catalog has exactly one setter. Identify by its
    # schema name even if the language of the prompt is different.
    choices = [
        t["name"]
        for t in c.tools
        if t["name"].startswith(("change_", "assign_", "set_", "edit_", "revise_"))
    ]
    assert len(choices) == 1, (c.uid, choices)
    return choices[0]


def check(label, panel, device):
    _, h = resources()
    parsed = rows(label, panel, device)
    response = list(
        map(json.loads, probe_path(label, panel, device).read_text().splitlines())
    )
    groups = defaultdict(Counter)
    for c, item, d in zip(cases(panel), response, parsed, strict=True):
        assert c.uid == d.uid == item["uid"]
        change = change_tool(c)
        needs = any(a["name"] == change for a in c.calls)
        actual = h._extract_tool_calls(item["response"]) if d.received else []
        assert len(actual) == d.received
        done = any(a.get("name") == change for a in actual if isinstance(a, dict))
        correct_names = sorted(
            str(a.get("name")) for a in actual if isinstance(a, dict)
        ) == sorted(a["name"] for a in c.calls) and len(actual) == len(c.calls)
        group = "change" if needs else ("other" if c.calls else "stop")
        for k in ("all", group, "group_" + c.group):
            z = groups[k]
            z["n"] += 1
            z["strict"] += d.ok
            z["any"] += bool(actual)
            z["asked_change"] += needs
            z["issued_change"] += done
            z["unasked_change"] += done and not needs
            z["missed_change"] += needs and not done
            z["exact_names"] += correct_names
            z["malformed"] += d.state in (
                "empty",
                "format",
                "malformed",
                "untagged",
                "truncated",
            )
    return dict(
        groups=dict(groups), pairs=coupled(parsed, panel) if panel in PAIRS else {}
    )


def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+", choices=PANELS)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    for n in a.names:
        for t in a.panels:
            z = check(n, t, a.device)
            path = OUT / f"behavior-{a.device}-{n}--{t}.json"
            if path.exists():
                assert json.loads(path.read_text()) == z
            else:
                save(path, z)
            g = z["groups"]["all"]
            print(
                n,
                t,
                g["strict"],
                g["unasked_change"],
                g["missed_change"],
                [v["calls_flipped"] for v in z["pairs"].values()],
                flush=True,
            )


if __name__ == "__main__":
    main()
