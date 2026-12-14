"""Describe what a delayed stop changes in free synthetic replies.

Language indicators and end punctuation identify samples for inspection.
They are not an additional success metric. Compare only paired, validated
responses produced by the unchanged generator. No external tool requests.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from .common import OUT, save
from .summary import rows
from .free import probe_path


def indicators(a, b):
    u = a["response"]
    v = b["response"]
    prose = v.split("<tool_call>")[0].strip()
    orig = u.split("<tool_call>")[0].strip()
    has = lambda s: any(c.isalpha() and not c.isascii() for c in s)
    ends = lambda s: bool(s) and s.rstrip("\n \"'’”)]}")[-1:] in {".", "!", "?"}
    return dict(
        n=True,
        changed=u != v,
        earlier=u != v and bool(v) and u.startswith(v),
        first=a["first"] != b["first"],
        changed_opening=a["any"] != b["any"],
        nonascii=has(prose),
        new_nonascii=has(prose) and not has(orig),
        broken=not b["any"] and not ends(prose),
        new_broken=not b["any"] and not ends(prose) and ends(orig),
        lost=a["any"] and not b["any"],
        late=b["any"] and not b["first"],
        excess=b["any"] and not b["expected"],
        late_excess=b["any"] and not b["expected"] and not b["first"],
        early_excess=b["any"] and not b["expected"] and b["first"],
        missed=not b["any"] and bool(b["expected"]),
    )


def evaluate(device, base, name, panel):
    a, b = (
        [*map(json.loads, probe_path(k, panel, device).read_text().splitlines())]
        for k in (base, name)
    )
    x, y = (rows(k, panel, device) for k in (base, name))
    total = Counter()
    by = {}
    for old, new, l, r in zip(a, b, x, y, strict=True):
        assert old["uid"] == new["uid"] == l.uid == r.uid
        t = indicators(old, new)
        t.update(win=r.ok and not l.ok, loss=l.ok and not r.ok, strict=r.ok)
        total.update(t)
        by[l.uid] = [k for k, v in t.items() if v and k != "n"]
    print(
        name,
        panel,
        *[
            total[k]
            for k in (
                "strict",
                "win",
                "loss",
                "first",
                "changed",
                "earlier",
                "new_nonascii",
                "new_broken",
                "early_excess",
                "late_excess",
                "missed",
            )
        ],
        flush=True,
    )
    return dict(totals=total, indicators=by)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--base", default="stage-steady")
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    z = {
        name: {p: evaluate(a.device, a.base, name, p) for p in a.panels}
        for name in a.names
    }
    save(OUT / f"afterword-{a.device}-{a.tag}.json", dict(base=a.base, data=z))
