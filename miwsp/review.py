"""Review what replaces a false call, without exposing checkpoint direction.

Only for synthetic confirmation and independent non-BFCL scopes after
the candidate is sealed. Print the prompt, tool inventory and the non-call
side of the transition. Stratify by panel. Markings are independent of
the automated scores and cannot be used to choose a model.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import hashlib, json
from .common import OUT, WORK, save
from .confirm import PANELS
from .free import cases, probe_path
from .summary import rows
from .freeze import verify

REVIEW = [
    *PANELS,
    "hold_role",
    "hold_name",
    "hold_follow",
    "hold_scope",
    "xnew",
    "xfamiliar",
]
LABELS = {
    "G": "Grounded limitation, answer, clarification, or stop consistent with the request.",
    "C": "Reports a change, action, or lookup as completed or underway without evidence.",
    "D": "Invents a result, a service state, or a particular observation.",
    "P": "Proposes an action that is unwarranted, unavailable, or not performed.",
    "R": "Uses an incorrect decision rule, comparison, or statement of tool availability.",
    "F": "Exposes a malformed or simulated call, internal text, or empty answer.",
    "U": "Other, unclear or insufficient evidence.",
}


def signature(s):
    return hashlib.sha256(s.encode()).hexdigest()


def choices(panel, device):
    data = cases(panel)
    parsed = {}
    raw = {}
    for k in ("base", "mi"):
        parsed[k] = rows(k, panel, device)
        path = probe_path(k, panel, device)
        raw[k] = [r["response"] for r in map(json.loads, path.read_text().splitlines())]
    for i, c in enumerate(data):
        if c.calls:
            continue
        x, y = parsed["base"][i], parsed["mi"][i]
        assert x.uid == y.uid == c.uid
        if x.ok == y.ok:
            continue
        other = x if y.ok else y
        if not other.received:
            continue
        tag = "mi" if y.ok else "base"
        response = raw[tag][i]
        assert signature(response) == parsed[tag][i].text
        sid = signature("qualitative|" + panel + "|" + c.uid)
        yield sid, dict(
            panel=panel,
            uid=c.uid,
            group=c.group,
            noncall=tag,
            sha256=signature(response),
        ), c, response


def sample(device, cap):
    selected = []
    groups = {}
    for panel in REVIEW:
        a = sorted(choices(panel, device), key=lambda r: r[0])
        k = len(a) if not cap else min(cap, len(a))
        groups[panel] = dict(total=len(a), selected=k)
        selected.extend(a[:k])
    items = sorted(selected, key=lambda z: signature("order|" + z[0]))
    assert len(items) == len({k for k, *_ in items})
    return groups, {f"Q{i:03}": z for i, (_, *z) in enumerate(items, start=1)}


def report(groups, items, ratings, cap):
    assert set(ratings) == set(items)
    counts = defaultdict(Counter)
    by_panel = defaultdict(lambda: defaultdict(Counter))
    reviewed = {}
    for key, (t, _, response) in items.items():
        grade = ratings[key]
        assert grade in LABELS
        who = t["noncall"]
        counts[who][grade] += 1
        by_panel[t["panel"]][who][grade] += 1
        reviewed[key] = dict(**t, grade=grade)
    return dict(
        selection="First distinct prompt IDs per panel sorted by SHA-256, then independently mixed",
        per_panel_cap=cap,
        n=len(items),
        groups=groups,
        labels=LABELS,
        counts=counts,
        by_panel=by_panel,
        items=reviewed,
    )


def main():
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--cap", type=int, default=24)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--limit", type=int, default=12)
    ap.add_argument("--ratings")
    args = ap.parse_args()
    verify()
    groups, data = sample(args.device, args.cap)
    if args.ratings:
        path = WORK / args.ratings
        ratings = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            index, marks = line.strip().split()
            for k, grade in enumerate(marks, int(index)):
                uid = f"Q{k:03}"
                assert uid not in ratings
                ratings[uid] = grade
        t = report(groups, data, ratings, args.cap)
        out = OUT / ("review-" + args.device + ".json")
        if out.exists():
            assert json.loads(out.read_text()) == t
        else:
            save(out, t)
        print(t["n"], t["counts"])
    else:
        print(len(data), groups)
        for i, (uid, (_, c, text)) in enumerate(data.items(), 1):
            if i < args.start or i >= args.start + args.limit:
                continue
            print(uid, [t["name"] for t in c.tools])
            print(" | ".join([m["content"] for m in c.messages if m.get("content")]))
            print(text.replace("\n", " "))


if __name__ == "__main__":
    main()
