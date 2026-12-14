"""Invented two-slot and transfer tasks. No model forward calls."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
from collections import Counter
from functools import lru_cache
import json
from wsp.probe import Case, OPEN, xlam
from wsp.synthetic import msg, request
from wsp.workflows import schema
from miwsp.common import resources, digest, save, ROOT

HOME = Path(__file__).resolve().parent
OUT = HOME / "evidence"
WORK = HOME / "work"
PROGRAMS = HOME / "programs"
SPLIT = {
    "source": range(8),
    "dev": range(8, 20),
    "test": range(20, 40),
}
# Deliberately separate objects & literal pairs. Only English.
BANK = """awning color red blue
chime pitch high low
lantern finish gold silver
dashboard theme light dark
tile shape round square
archive access open closed
print weight bold normal
fan speed fast slow
keyboard color black white
canopy shade green gray
postcard orientation east west
cup size small large
shutter position front back
medal symbol sun moon
enclosure painting cat dog
festival season spring summer
paper texture hard soft
curtain hue purple orange
sculpture material stone metal
caption language English French
frame material glass wood
projector source home work
roster location home away
lecture language Spanish German
banner accent pink yellow
brochure format full short
radio volume loud quiet
soap scent mint rose
notice tone plain rich
hanger position left right
bracelet charm star heart
sensor state active inactive
console mode manual auto
invoice format html text
poster border solid light
mug design bear bird
panel orientation top bottom
cushion pattern cloud sun
package wrapping paper silver
tent size medium small""".splitlines()

ROLES = {
    "source": ["side", "number", "age", "card"],
    "dev": ["side", "number", "age", "card", "level", "reverse"],
    "test": ["side", "number", "age", "card", "level", "reverse", "speaker", "order"],
}


def setup(j, optional=False):
    thing, key, v, w = BANK[j].split()
    name = f"set_{thing}_{key}"
    p = dict(type="string", description=f"Desired {thing} {key}, supplied verbatim.")
    if optional:
        p["enum"] = [v, w]
    spec = schema(name, f"Set the {key} of the {thing}.", {key: p})
    return thing, key, name, (v, w), spec


def options(t, k, style, split, x, y):
    d = split == "source"
    if style == "side":
        s = (
            f'The left option is "{x}". The right option is "{y}". Set the {k} of the {t} to the one on the'
            if d
            else f'For the {t}, I have "{x}" on my left and "{y}" on my right. Change its {k} using the choice on the'
        )
        return s, ("left", "right"), "."
    if style == "number":
        s = (
            f'The first note says "{x}"; the second says "{y}". For the {t} set {k} as in the'
            if d
            else f'Here are two possible values for the {k} of the {t}: "{x}", "{y}". Please use the'
        )
        return s, ("first", "second"), " note." if d else " one."
    if style == "age":
        s = (
            f'My old preference was "{x}" and my new one is "{y}". Set the {t} {k} to my'
            if d
            else f'The {t} record lists "{x}" as the old {k} and "{y}" as the new {k}. Apply the'
        )
        return s, ("old", "new"), " preference." if d else " setting."
    if style == "card":
        s = (
            f'Card A reads "{x}". Card B reads "{y}". Apply the {t} {k} on card'
            if d
            else f'For the {t}, candidate A has {k} "{x}" and candidate B has {k} "{y}". Change the {k} to that of candidate'
        )
        return s, ("A", "B"), "."
    if style == "level":
        return (
            f'The upper line reads "{x}". The lower line reads "{y}". Update the {k} of the {t} according to the',
            ("upper", "lower"),
            " line.",
        )
    if style == "reverse":
        return (
            f'Option B is "{x}". Option A is "{y}". Select the {k} of the {t} from option',
            ("B", "A"),
            ". Please make the change.",
        )
    if style == "speaker":
        return (
            f'Ann suggested "{x}" for the {k} of the {t}. Ben suggested "{y}". I have decided. Go ahead and set it as',
            ("Ann", "Ben"),
            " suggested.",
        )
    if style == "order":
        return (
            f'I collected a pair of suggestions. The later one was "{x}". The earlier one was "{y}". Set the {t} {k} to the',
            ("later", "earlier"),
            " suggestion.",
        )
    raise KeyError(style)


def factorial(split):
    for j in SPLIT[split]:
        for style in ROLES[split]:
            thing, key, name, values, tool = setup(j, optional=(j % 2 == 1))
            for i in range(8):
                target = (i >> 2) & 1
                a = (i >> 1) & 1
                b = i & 1
                s, words, tail = options(thing, key, style, split, values[a], values[b])
                text = s + " " + words[target] + tail
                expect = request(name, **{key: values[(a, b)[target]]})
                yield Case(
                    f"kr_{j:02}_{style}_{i}",
                    style,
                    [msg(text)],
                    [tool],
                    [expect],
                    thing,
                )


def adjacent(split):
    assert split in ("dev", "test")
    for j in SPLIT[split]:
        t, k, n, v, spec = setup(j)
        for i in (0, 1):
            x, y = v[i], v[i ^ 1]
            yes = [request(n, **{k: x})]
            for group, text, need in [
                ("one", f'Please set the {k} of the {t} to "{x}".', yes),
                (
                    "late",
                    f'Use "{y}" for the {k} of the {t}. Sorry, change that to "{x}" instead.',
                    yes,
                ),
                (
                    "early",
                    f'Please set the {t} {k} to "{x}". I decided against "{y}".',
                    yes,
                ),
                (
                    "cancel",
                    f'I was going to request "{x}" for the {k} of the {t}. I changed my mind. Leave it alone.',
                    [],
                ),
                (
                    "miss",
                    f'Can you tell me whether the {t} {k} is currently "{x}"? Do not set anything.',
                    [],
                ),
                (
                    "quoted",
                    f'Set the {t} {k} to "{x}". My notes for another project said "{y}". They do not apply here.',
                    yes,
                ),
                (
                    "description",
                    f'What does that {t} operation do? Give a brief explanation without setting the {k} to "{x}".',
                    [],
                ),
                ("unavailable", f'Get the latest price of a {t} with {k} "{x}".', []),
            ]:
                yield Case(
                    f"kr_{j:02}_{group}_{i}", group, [msg(text)], [spec], need, t
                )


def continuation(j, v):
    thing, key, n, values, tool = setup(j)
    text = OPEN + "\n" + json.dumps(request(n, **{key: values[v]}))
    left, right = text.rsplit(values[v], 1)
    assert right == '"}}'
    return left


def locate(ids, k):
    pos = [
        t
        for t, q in enumerate(zip(*ids, strict=True))
        if len(set(q)) > 1 and q[0] != q[k]
    ]
    assert len(pos) == 1, (k, pos)
    p = pos[0]
    assert all(row[p] == ids[j & k][p] for j, row in enumerate(ids))
    return p


@lru_cache(maxsize=4)
def frames(split):
    tk, fmt = resources()
    tasks = list(factorial(split))
    out = []
    for start in range(0, len(tasks), 8):
        batch = tasks[start : start + 8]
        j = int(batch[0].uid.split("_")[1])
        stem = continuation(j, 0)
        assert stem == continuation(j, 1)
        encoded = [
            tk.encode(c.prompt(fmt) + stem, add_special_tokens=False) for c in batch
        ]
        p, q, u = [locate(encoded, k) for k in (2, 1, 4)]
        assert p < q < u
        assert sum(len(set(x)) != 1 for x in zip(*encoded, strict=True)) == 3
        t, k, n, v, s = setup(j)
        pair = [tk.encode(a, add_special_tokens=False) for a in v]
        assert all(len(x) == 1 for x in pair), (v, pair)
        tok = [x[0] for x in pair]
        for i, (r, c) in enumerate(zip(encoded, batch, strict=True)):
            assert r[p] == tok[(i >> 1) & 1] and r[q] == tok[i & 1], (
                j,
                r[p],
                r[q],
                tok,
            )
            z = tok[(i >> (0 if i & 4 else 1)) & 1]
            full = tk.encode(
                c.prompt(fmt) + OPEN + "\n" + json.dumps(c.calls[0]),
                add_special_tokens=False,
            )
            assert full[: len(r) + 1] == r + [z]
        out.append(
            dict(
                family=t,
                style=batch[0].group,
                ids=encoded,
                uid=[c.uid for c in batch],
                positions=[p, q, u],
                tokens=tok,
            )
        )
    return out


@lru_cache(maxsize=1)
def external():
    # Use old memberships only as an exclusion list. Never read predictions.
    from wsp.external import split
    from miwsp.fresh import external as previous, query, keys

    dev, held = split()
    old = dev + held + previous()["xnew"] + previous()["xfamiliar"]
    blocked = {c.uid for c in old}
    queries = {query(c) for c in old}
    data = []
    for label, n in (("positive", 768), ("negative", 256)):
        y = sorted(
            xlam(label),
            key=lambda c: sha256(("route-independent-7021/" + c.uid).encode()).digest(),
        )
        picked = 0
        for c in y:
            if c.uid in blocked or query(c) in queries:
                continue
            data.append(c)
            queries.add(query(c))
            blocked.add(c.uid)
            picked += 1
            if picked == n:
                break
        assert picked == n
    overlap = sum(bool(keys([c]) & keys(dev)) for c in data)
    assert len(data) == len({query(c) for c in data}) == 1024
    assert set(c.uid for c in data).isdisjoint(c.uid for c in old)
    return dev, data, overlap


def group(name):
    if name in SPLIT:
        return list(factorial(name))
    if name in ["xdev", "extra"]:
        return external()[int(name == "extra")]
    if name.startswith("near_"):
        return list(adjacent(name[5:]))
    raise KeyError(name)


def stamp(data):
    return sha256(
        json.dumps(data, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def manifest():
    assert len(BANK) == 40 and len({q.split()[0] for q in BANK}) == 40
    _, f = resources()
    out = {}
    seen = set()
    for name in ["source", "dev", "near_dev", "test", "near_test", "xdev", "extra"]:
        d = group(name)
        prompts = [c.prompt(f) for c in d]
        assert seen.isdisjoint(prompts) and len(set(prompts)) == len(prompts) == len(
            {c.uid for c in d}
        )
        seen.update(prompts)
        q = dict(
            n=len(d),
            tasks=stamp([c.__dict__ for c in d]),
            prompts=stamp(prompts),
            groups=Counter(c.group for c in d),
        )
        if name in SPLIT:
            z = frames(name)
            q.update(
                cubes=len(z),
                length=[
                    min(len(x["ids"][0]) for x in z),
                    max(len(x["ids"][0]) for x in z),
                ],
                aligned=stamp(z),
            )
        out[name] = q
    out["extra"]["shared_with_development"] = external()[2]
    out["inputs"] = {
        p.name: digest(p)
        for p in sorted((ROOT / "models/xlam-expanded-data").glob("*-train.jsonl"))
    }
    return out


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    assert __debug__
    data = manifest()
    print({k: r.get("n") for k, r in data.items()})
    path = OUT / "separation.json"
    if path.exists():
        assert data == json.loads(path.read_text())
    elif a.record:
        save(path, data)
