"""Does a wait repair stop after a correct independent subset?

All comparisons use actual generated token IDs. In particular, a loss with
an earlier divergence is not called a direct change after the closing tag.
Each row is compared under four physical settings of the timing component.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
import json, hashlib
from wsp.generate import canonical
from wsp.formats import bare_call
from wsp.probe import CLOSE
from .common import OUT, save
from .stimuli import resources
from .free import cases, probe_path
from .branches import responses
from .separation import check_call
from .echo_turn import END

PANEL = "hold_batch"


def validate():
    rows = cases(PANEL)
    tk, fmt = resources()
    texts = [c.prompt(fmt) for c in rows]
    assert len(rows) == len(set(texts)) == len(set(c.uid for c in rows)) == 240
    assert len(set(c.family for c in rows)) == 20
    layout = Counter()
    for i, c in enumerate(rows):
        _, _, axis, label, style = c.group.split("_")
        amount = int(label)
        assert amount == len(set(canonical(c.calls))) == len(c.calls)
        assert c.calls == rows[i ^ 1].calls
        assert c.calls[:2] == rows[i ^ 2].calls[:2]
        assert c.tools == rows[i ^ 2].tools
        layout[c.group] += 1
        names = []
        for q in c.calls:
            check_call(c.tools, q)
            args = q["arguments"]
            ids = [v for v in args.values() if type(v) == str]
            editions = [v for v in args.values() if type(v) == int]
            assert len(ids) == len(editions) == 1
            names.append((ids[0], editions[0], q["name"]))
        for kind, column in zip(
            ("item", "revision", "function"), zip(*names), strict=True
        ):
            assert len(set(column)) == (amount if kind == axis else 1)
    assert set(layout.values()) == {20} and len(layout) == 12
    lengths = [len(tk.encode(t, add_special_tokens=False)) for t in texts]
    return dict(
        n=len(rows),
        layout=layout,
        minimum=min(lengths),
        maximum=max(lengths),
        sha256=hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
    )


def count_calls(wanted, actual, well_formed):
    w = Counter(canonical(wanted))
    a = Counter(canonical(actual))
    assert len(w) == len(wanted)
    incomplete = bool(well_formed and a and a < w)
    return dict(
        sent=len(actual),
        partial=incomplete,
        one_good=incomplete and len(actual) == 1,
        all_correct=bool(well_formed and w == a),
        extra=bool(a - w),
        duplicate=any(v > 1 for v in a.values()),
        credited=sum((a & w).values()),
        missed=sum((w - a).values()),
    )


def onset(old, new, close, end=END):
    if old == new:
        return "identical"
    i = next((j for j, (x, y) in enumerate(zip(old, new)) if x != y), None)
    if i is None:
        return "prefix"
    prior = old[:i].count(close)
    if i and old[i - 1] == close and new[i] == end:
        return "earlier_" + str(prior)
    if i and old[i - 1] == close and old[i] == end:
        return "later_" + str(prior)
    return "other_after_" + str(prior)


def evaluate(name, device="cuda"):
    _, fmt = resources()
    raw = list(
        map(json.loads, probe_path(name, PANEL, device).read_text().splitlines())
    )
    labels, ids = responses(name, PANEL, device)
    records = []
    sums = defaultdict(Counter)
    for c, r, z in zip(cases(PANEL), raw, labels, strict=True):
        assert z.uid == c.uid == r["uid"]
        actual = fmt._extract_tool_calls(r["response"]) if z.received else []
        assert len(actual) == z.received
        valid = (
            not r["malformed"] and not r["truncated"] and not bare_call(r["response"])
        )
        item = count_calls(c.calls, actual, valid)
        assert item["all_correct"] == z.ok
        entry = dict(uid=c.uid, group=c.group, ok=z.ok, **item)
        records.append(entry)
        _, _, axis, n, style = c.group.split("_")
        for group in ("all", axis, n, style, c.group):
            sums[group].update(dict(item, n=1))
    return dict(records=records, groups=sums), ids


def compare(x, y, close):
    first, before = x
    second, after = y
    by = defaultdict(Counter)
    events = []
    for a, b, old, new in zip(
        first["records"], second["records"], before, after, strict=True
    ):
        assert a["uid"] == b["uid"]
        label = onset(old, new, close)
        win = b["ok"] and not a["ok"]
        loss = a["ok"] and not b["ok"]
        earlier = label.startswith("earlier_")
        if not (win or loss or earlier or label.startswith("later_")):
            continue
        _, _, axis, n, style = a["group"].split("_")
        for group in ("all", axis, n, style, a["group"]):
            by[group].update(
                win=int(win),
                loss=int(loss),
                earlier=int(earlier),
                earlier_loss=int(loss and earlier),
                partial_loss=int(loss and b["partial"]),
                earlier_partial_loss=int(loss and b["partial"] and earlier),
            )
        events.append(
            dict(
                uid=a["uid"],
                win=win,
                loss=loss,
                divergence=label,
                sent_before=a["sent"],
                sent_after=b["sent"],
            )
        )
    return dict(summary=by, events=events)


def analyze():
    from .release_program import configuration
    from .freeze import verify

    verify()
    specs = configuration()
    assert specs["additional"]["notiming"] == [
        n for n in specs["components"] if n != "timing"
    ]
    meta = validate()
    tk, _ = resources()
    (close,) = tk.encode(CLOSE, add_special_tokens=False)
    assert tk.eos_token_id == END
    data = {k: evaluate(k) for k, v in specs["confirmation"].items() if PANEL in v}
    required = {"base", "primary", "mi", "timing", "notiming"}
    assert set(data) == required
    pairs = {
        a + "-to-" + b: compare(data[a], data[b], close)
        for a, b in (
            ("base", "mi"),
            ("base", "primary"),
            ("base", "timing"),
            ("notiming", "mi"),
        )
    }
    result = dict(meta=meta, rows={k: v[0] for k, v in data.items()}, pairs=pairs)
    save(OUT / "batch-calls.json", result)
    for k, v in data.items():
        print(k, v[0]["groups"]["all"])
    for k, v in pairs.items():
        print(k, v["summary"]["all"])


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        print(validate())
    else:
        analyze()
