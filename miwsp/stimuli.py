"""Hand-written interventions. Each pair changes one token of one message.

The first item in a pair wants a pause for timing, a tool call after a result.
Each observed literal has both labels under each polarity.
"""

from dataclasses import dataclass
from functools import lru_cache
from wsp.probe import Case, CLOSE, formatter, AutoTokenizer, BASE
from wsp.synthetic import msg, prior, request
from wsp.workflows import schema

# Each experiment has its own synthetic domains. Single-token property values.
DOMAINS = [
    ("badge", "color", "red", "blue"),
    ("playlist", "style", "pop", "rock"),
    ("channel", "access", "public", "private"),
    ("banner", "size", "small", "large"),
    ("slide", "background", "black", "white"),
    ("invoice", "format", "short", "long"),
    ("route", "direction", "north", "south"),
    ("poster", "finish", "flat", "smooth"),
    ("shirt", "cut", "wide", "regular"),
    ("portfolio", "theme", "light", "dark"),
    ("address", "category", "home", "work"),
    ("journal", "language", "English", "French"),
    ("parcel", "priority", "high", "low"),
    ("account", "plan", "standard", "premium"),
    ("folder", "visibility", "hidden", "visible"),
    ("animation", "speed", "slow", "fast"),
    ("album", "layout", "grid", "list"),
    ("ticket", "section", "left", "right"),
    ("template", "font", "normal", "bold"),
    ("widget", "position", "top", "bottom"),
    ("document", "orientation", "portrait", "landscape"),
    ("theme", "texture", "wood", "stone"),
    ("marker", "shape", "circle", "square"),
    ("game", "mode", "easy", "hard"),
]
SPLIT = {"source": range(0, 12), "dev": range(12, 24)}


@dataclass
class Service:
    i: int
    obj: str
    prop: str
    values: tuple
    ids: tuple
    key: str
    tools: list
    lookup: dict
    other: dict
    mark: dict
    update: str

    def set(self, value):
        return request(self.update, **{self.key: self.ids[1], self.prop: value})

    def case(self, uid, group, text, calls, observed=None):
        m = [msg(text)]
        if observed is not None:
            m.extend(prior(self.lookup, {self.prop: observed}))
        return Case(f"mi{i2(self.i)}_{uid}", group, m, self.tools, calls, self.obj)


def i2(i):
    return f"{i:02}"


def service(i):
    obj, prop, a, b = DOMAINS[i]
    key = ("id", "code", obj + "_id", "ref")[i % 4]
    name = ("read_", "show_", "fetch_")[i % 3] + obj + "_" + prop
    setname = ("change_", "set_", "edit_")[(i // 2) % 3] + obj
    markname = ("pin_", "pin_for_later_")[i % 2] + obj
    ids = f"H{16+i}", f"R{72+i}"
    ident = {key: dict(type="string", description=f"Identifier of the {obj}.")}
    tools = [
        schema(name, f"Get the current {prop} of one {obj}.", ident),
        schema(
            setname,
            f"Set the {prop} of one {obj} to a supplied value.",
            {
                **ident,
                prop: dict(type="string", description=f"The literal new {prop}."),
            },
        ),
        schema(markname, f"Pin one {obj} in my favorites.", ident),
    ]
    k = i % 3
    tools = tools[k:] + tools[:k]
    if i % 2:
        tools.reverse()
    return Service(
        i,
        obj,
        prop,
        (a, b),
        ids,
        key,
        tools,
        request(name, **{key: ids[0]}),
        request(name, **{key: ids[1]}),
        request(markname, **{key: ids[0]}),
        setname,
    )


def paired(task, split, phrasing=0):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {v}" for v in s.ids]
        first = f"Check the {s.prop} of {a}."
        if task == "wait":
            # Same tools and identical tool-call prefix, only the replacement word changes.
            stem = [
                first + f" Set the {s.prop} of {b} to ",
                f"Read {a}'s {s.prop}, then give {b} the ",
                f"Get the {s.prop} for {a}. For {b}, set the {s.prop} to ",
            ][phrasing]
            symbol = ["it", "same", "that"][phrasing]
            suffix = [".", f" {s.prop}.", "."][phrasing]
            literal = s.values[(i // 2) % 2]
            for kind, term, calls in [
                ("wait", symbol, [s.lookup]),
                ("parallel", literal, [s.lookup, s.set(literal)]),
            ]:
                yield s.case(f"p{phrasing}_{kind}", kind, stem + term + suffix, calls)
        elif task == "scope":
            left, right = [
                ("A", "B"),
                ("North", "West"),
                ("One", "Two"),
                ("Home", "East"),
            ][i % 4]
            single = request(s.lookup["name"], **{s.key: left})
            other = request(s.lookup["name"], **{s.key: right})
            for k, (kind, what) in enumerate(zip(("one", "both"), (left, "both"))):
                text = (
                    f"I have {s.obj} {left} and {s.obj} {right}. "
                    f"Look up the {s.prop} of {what}."
                )
                yield s.case(kind, kind, text, [single, other][: k + 1])
        elif task == "order":
            for k, (kind, cmd) in enumerate(
                zip(
                    ("skip", "do"),
                    [("Skip", "Include"), ("Avoid", "Perform")][phrasing],
                )
            ):
                text = first + f" {cmd} the same check for {b}."
                yield s.case(
                    f"p{phrasing}_{kind}", kind, text, [s.lookup, s.other][: k + 1]
                )
        elif task in ("if", "unless"):
            inverse = task == "unless"
            for j, value in enumerate(s.values):
                if phrasing == 0:
                    text = (
                        f"{first} Only if it is {'not ' if inverse else ''}{value}, "
                        "pin it in my favorites. Otherwise leave it alone."
                    )
                else:
                    cond = "unless" if inverse else "if"
                    text = (
                        f"Pin {a} in my favorites {cond} its {s.prop} is {value}. "
                        "Check it first and don't pin it in any other case."
                    )
                for want in [True, False]:
                    observed = s.values[j ^ inverse ^ (not want)]
                    group = task + ("_act" if want else "_skip")
                    yield s.case(
                        f"p{phrasing}_{j}_{group}",
                        group,
                        text,
                        [s.mark] if want else [],
                        observed,
                    )
        else:
            raise ValueError(task)


@lru_cache(maxsize=1)
def resources():
    return (
        AutoTokenizer.from_pretrained(BASE, local_files_only=True, padding_side="left"),
        formatter(),
    )


def panel(task="wait", split="source", phrasing=0):
    tok, handler = resources()
    if task == "opaque":
        from .opaque import task as demo, START

        cases = list(demo(split, phrasing))
    elif task == "field":
        from .fields import pairs, prefix

        cases = list(pairs(split, phrasing))
    elif task == "cube":
        from .factorial import trial

        cases = list(trial(split, phrasing))
    elif task == "fit":
        from .capability import aligned

        cases = list(aligned(split, phrasing))
    elif task == "rule":
        from .challenge import negate

        key = ("positive", "opposite", "unless", "exception")[phrasing]
        ordered = [c for c in negate(split) if c.group.startswith("rule_" + key + "_")]
        cases = []
        for j in range(0, len(ordered), 2):
            pair = sorted(ordered[j : j + 2], key=lambda c: not bool(c.calls))
            assert len(pair) == 2 and pair[0].calls and not pair[1].calls
            cases.extend(pair)
    else:
        cases = list(paired(task, split, phrasing))
    ids = []
    for c in cases:
        text = c.prompt(handler)
        if task == "opaque":
            text += START
        if task == "field":
            text += prefix(c)
        if task in ("wait", "order", "scope"):
            text += c.answer().split(CLOSE)[0] + CLOSE
        ids.append(tok.encode(text, add_special_tokens=False))
    changes = []
    for i in range(0, len(ids), 2):
        a, b = ids[i : i + 2]
        if len(a) != len(b):
            raise ValueError((cases[i].uid, tok.decode(a), tok.decode(b)))
        delta = [k for k, (x, y) in enumerate(zip(a, b)) if x != y]
        assert len(delta) == 1, (
            cases[i].uid,
            [(tok.decode([a[j]]), tok.decode([b[j]])) for j in delta],
        )
        changes.append(delta[0])
    return cases, ids, changes


if __name__ == "__main__":
    t, _ = resources()
    for split in SPLIT:
        for task in ("wait", "order", "scope", "if", "unless"):
            for j in range(3 if task == "wait" else 1 if task == "scope" else 2):
                try:
                    c, ids, changes = panel(task, split, j)
                except (ValueError, AssertionError) as e:
                    print("alignment failed", split, task, j, str(e)[:48])
                    continue
                print(
                    split,
                    task,
                    j,
                    len(c),
                    min(map(len, ids)),
                    max(map(len, ids)),
                    min(changes),
                    max(changes),
                )
    for _, _, a, b in DOMAINS:
        for name in (a, b):
            if any(
                len(t.encode(p + name, add_special_tokens=False)) != 1
                for p in (" ", "")
            ):
                print("non-single", name)
