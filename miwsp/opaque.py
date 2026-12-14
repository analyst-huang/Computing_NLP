"""Separate a requested operation, a catalog slot and a label to copy.

The two arbitrary labels, two descriptions, and query are permuted
independently. A paired donor changes one role without changing the other
two, or moves both tools as a unit while keeping the correct name fixed.
Inputs, labels and tool schemas are independent inventions.
"""

from argparse import ArgumentParser
from .common import OUT, torch, model_at, save, cache
from .stimuli import service, resources, SPLIT
from .name_probe import START
from wsp.probe import Case
from wsp.synthetic import request, msg, prior
from wsp.workflows import schema

RAW = "alpha beta delta gamma echo omega sun moon river stone silver gold north south west east nova snow rain mint lime amber leaf sky cat dog tea lake wave pine spring summer horse bird rose cloud salt brick sand key door chair table light dark flash paper coin".split()
VERBS = "Pin Archive|Open Close|Hide Show|Export Print|Save Send|Restore Delete|Store Copy|Start Stop|Print Archive|Upload Download|Add Delete|Move Copy".split(
    "|"
)
MOVES = dict(
    query=1,
    descriptions=3,
    names=5,
    order=6,
    query_descriptions=2,
    query_names=4,
    all=7,
)


def properties(i):
    words = RAW[2 * i : 2 * i + 2]
    assert len(words) == 2
    return words, VERBS[(i % 12 + (5 if i >= 12 else 0)) % 12].split()


def task(split, previous):
    assert previous in (0, 1)
    for i in SPLIT[split]:
        s = service(i)
        pair, operations = properties(i)
        a, b = (f"{s.obj} {t}" for t in s.ids)
        for j in range(8):
            n = (j >> 2) & 1
            d = (j >> 1) & 1
            q = (j & 1) ^ n ^ d
            params = {
                s.key: dict(type="string", description=f"Reference for a {s.obj}.")
            }
            tools = [
                schema(
                    pair[n ^ r],
                    f"{operations[d^r]} a {s.obj} by its reference.",
                    params,
                )
                for r in range(2)
            ]
            text = f"{operations[q]} {b}."
            history = [msg(text)]
            if previous:
                x = s.values[0]
                lead = (
                    f"Look up the {s.prop} of {a}. If you get {x}, do the following. "
                )
                history = [msg(lead + text + " Otherwise stop.")] + prior(
                    s.lookup, {s.prop: x}
                )
                tools.insert(
                    i % 3, next(t for t in s.tools if t["name"] == s.lookup["name"])
                )
            gold = request(pair[j & 1], **{s.key: s.ids[1]})
            yield Case(
                f"opaque_{previous}_{i}_{j}",
                f"opaque_{previous}_{q}",
                history,
                tools,
                [gold],
                s.obj,
            )


def positions(split, k):
    tk, fmt = resources()
    cs = list(task(split, k))
    assert len(cs) == 96
    ids = [tk.encode(c.prompt(fmt) + START, add_special_tokens=False) for c in cs]
    report = []
    for offset, i in enumerate(SPLIT[split]):
        labels, verbs = properties(i)
        parts = ids[offset * 8 : offset * 8 + 8]
        assert len(set(map(len, parts))) == 1
        points = {}
        for role, mask in MOVES.items():
            changed = [
                [
                    m
                    for m, (u, v) in enumerate(
                        zip(parts[j], parts[j ^ mask], strict=True)
                    )
                    if u != v
                ]
                for j in range(8)
            ]
            assert changed.count(changed[0]) == 8
            points[role] = changed[0]
        assert (
            len(points["query"]) == 1
            and len(points["names"]) == len(points["descriptions"]) == 2
        )
        assert set(points["order"]) == set(points["names"] + points["descriptions"])
        assert len(points["all"]) == 5
        for role, words in (("names", labels), ("descriptions", verbs)):
            assert [tk.decode([parts[0][j]]).strip() for j in points[role]] == words
        prefix = parts[0]
        names = [tk.encode(c, add_special_tokens=False) for c in labels]
        assert all(len(t) == 1 for t in names)
        for j in range(8):
            c = cs[offset * 8 + j]
            target = c.calls[0]["name"]
            v = tk.encode(c.prompt(fmt) + START + target, add_special_tokens=False)
            assert v == parts[j] + names[j & 1]
        report.append(
            dict(
                at=offset * 8,
                tokens=[t[0] for t in names],
                length=len(prefix),
                positions={
                    role: [t - len(prefix) for t in pts] for role, pts in points.items()
                },
            )
        )
    return report


def refs(split, k):
    z = positions(split, k)
    tokens = torch.tensor([b["tokens"] for b in z]).repeat_interleave(8, 0)
    n = len(tokens)
    j = torch.arange(n)
    return tokens[j, j % 2], tokens[j, 1 - j % 2]


def metric(logits, want, alt):
    assert logits.ndim == 3
    j = torch.arange(len(want), device=logits.device)
    w = logits[:, j, want].float()
    v = logits[:, j, alt].float()
    best = logits.max(-1)
    return torch.stack(
        [
            w - v,
            (best.indices == want).float(),
            (best.indices == alt).float(),
            best.indices.float(),
            w,
            best.values.float(),
        ],
        -1,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="*")
    a = ap.parse_args()
    assert len(set(RAW)) == len(RAW) == 48
    for split in ("source", "dev"):
        for prior_type in (0, 1):
            key = f"opaque-{split}-{prior_type}"
            z = positions(split, prior_type)
            save(OUT / f"alignment-{key}.json", z)
            print(key, z[0], flush=True)
    if a.tags:
        m = model_at()
        for name in a.tags:
            assert name.startswith("opaque-")
            cache(name, m)
