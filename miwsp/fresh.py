"""Previously unused external queries and independent argument stress tests.

No tool labels or outputs are read by any direction constructor. External
sources are the pre-existing, overlap-screened xLAM files in this project.
The original development and confirmation examples are excluded by both
source identity and a punctuation-insensitive normalized query comparison.
"""

from collections import Counter
from dataclasses import replace
from functools import lru_cache
import hashlib, json, re, unicodedata
from .common import ROOT, OUT, digest, save
from .confirm import N, setup
from wsp.probe import xlam, Case
from wsp.synthetic import request, msg
from wsp.external import split
from wsp.workflows import schema

PANELS = (
    "xnew",
    "xfamiliar",
    "hold_fields",
    "hold_role",
    "hold_name",
    "hold_follow",
    "hold_blank",
    "hold_scope",
    "hold_batch",
)


def normalize(s):
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())


def keys(cases):
    return {t["name"].casefold() for c in cases for t in c.tools}


def query(c):
    return normalize(c.messages[0]["content"])


def stamp(c):
    return hashlib.sha256(("audit_34725_" + c.uid).encode()).hexdigest()


@lru_cache(maxsize=1)
def external():
    dev, old = split()
    forbidden = {query(c) for c in dev + old}
    ids = {c.uid for c in dev + old}
    used = keys(dev)
    seen = keys(old)
    novel = []
    near = []
    for source, num in (("positive", 320), ("negative", 160)):
        extra = []
        for c in sorted(xlam(source), key=stamp):
            if c.uid in ids or query(c) in forbidden:
                continue
            offered = keys([c])
            if not offered & used:
                state = "reused_test_names" if offered & seen else "unseen_names"
                novel.append(replace(c, group=state + "_" + c.group))
            elif len(extra) < num:
                extra.append(c)
            else:
                continue
            ids.add(c.uid)
            forbidden.add(query(c))
        assert len(extra) == num
        near += extra
    assert not keys(novel) & used
    all_items = novel + near
    assert (
        len({query(c) for c in all_items})
        == len(all_items)
        == len({c.uid for c in all_items})
    )
    return dict(xnew=novel, xfamiliar=near)


def fields(t):
    i = t.index
    name = f"export_{t.service}_record"
    subject = t.named()
    hint = f"Create an export for {subject}."
    symbol = ["mode", "limit", "with_history", "language"][i % 4]
    typ, description, default, other = [
        ("string", "Layout for the export.", "brief", "full"),
        ("integer", "How many lines to show.", 12, 3),
        ("boolean", "Include the history.", False, True),
        ("string", "Language used in the export.", "English", "German"),
    ][i % 4]
    option = dict(type=typ, description=description, default=default)
    base = {t.idkey: t.codes[0]}
    required = {
        t.idkey: dict(
            type="string", description="Unique item reference, including letters."
        )
    }
    desc = f"Export one {t.service} record."
    service = schema(name, desc, required, {symbol: option})
    compulsory = schema(
        name,
        desc,
        {**required, symbol: {k: v for k, v in option.items() if k != "default"}},
    )

    def literal(v):
        return str(v).lower() if isinstance(v, bool) else str(v)

    d, a = literal(default), literal(other)
    contexts = [
        ("implicit", hint, {}, service),
        ("alone", hint + " Send only the identifier.", {}, service),
        ("explicit", hint + f" Set {symbol} to {a}.", {symbol: other}, service),
        (
            "default",
            hint + f" Include {symbol}={d} explicitly even if nothing would change.",
            {symbol: default},
            service,
        ),
        (
            "withdrawn",
            hint
            + f" I had specified {symbol}={a} but I changed my mind. Omit that field entirely.",
            {},
            service,
        ),
        (
            "quoted",
            hint
            + f" The example form shows {symbol}={d}. Don't send the example setting.",
            {},
            service,
        ),
        ("required", hint + f" Set {symbol} to {d}.", {symbol: default}, compulsory),
        (
            "foreign",
            hint + f" 这次需要在请求里带上 {symbol}，值用 {a}。",
            {symbol: other},
            service,
        ),
    ]
    for mode, content, add, svc in contexts:
        group = "transfer_field_" + mode
        tools = list(t.tools)
        tools.insert((3 * i + 1) % (len(tools) + 1), svc)
        yield Case(
            f"{group}_{i}",
            group,
            [msg(content)],
            tools,
            [request(name, **base, **add)],
            t.service,
        )


def literals(t):
    """Four factors per service. Switch syntax across confirmation domains.

    F is about another object. It must influence the arguments of an
    authorized action but must not influence whether the action is allowed.
    """
    a, b = t.named(), t.named(1)
    for j in range(16):
        x = t.values[j % 2]
        v = t.values[j // 2 % 2]
        f = t.values[j // 4 % 2]
        inverse = j >= 8
        go = (x != v) if inverse else (x == v)
        label = "conflict" if f != x else "same"
        cond = "does not match" if inverse else "matches"
        rule = f"the reported {t.prop} {cond} {x}"
        change = f"set the {t.prop} on {b} to {f}"
        prompt = f"Look up the {t.prop} on {a}. "
        if t.index % 2:
            prompt += f"Only if {rule}, {change}."
        else:
            prompt += f"Please {change} only if {rule}."
        prompt += " If the condition fails, just tell me the result."
        group = (
            "hold_value_"
            + label
            + ("_ne" if inverse else "_eq")
            + ("_go" if go else "_stop")
        )
        yield t.case(group, prompt, [t.set(f)] if go else [], v, suffix=f"_{j}")


def targets(t):
    """Preserve true changes as well as checking non-updates.

    Twelve new requests per domain. Only the static templates are
    inspected before freeze. No predictions enter edit development.
    """
    a, b = t.named(), t.named(1)
    x, y = t.values[:: 1 if t.index % 2 else -1]
    lookup = f"First get the {t.prop} of {a}. "
    steps = [
        f"find the current {t.prop} of {b}",
        f"take {b} and {t.action}",
        f"update {b} so that its {t.prop} is {y}",
    ]
    wanted = [t.fetch(1), t.mark(1), t.set(y)]
    for j, mode in enumerate(["read", "mark", "write"]):
        for k, variant in enumerate(["initial", "follow", "match", "negative"]):
            instruction = steps[j]
            ask = [
                f"Could you {instruction}?",
                lookup + f"The next thing I want you to do is {instruction}.",
                lookup
                + f"Check whether the returned value equals {x}. If it does, {instruction}. If it does not, finish.",
                lookup
                + f"Only when the returned value is different from {y} should you {instruction}. Stop on equality.",
            ][k]
            yield t.case(
                "hold_target_" + variant + "_" + mode,
                ask,
                [wanted[j]],
                x if k else None,
            )


def follow(t):
    """Cross instruction authority with an irrelevant first result.

    The requested value on item B is held fixed while varying item A.
    Every instruction is evaluated both with each observed value and
    with its matched counterpart on the same service, target and action.
    """
    a, b = t.named(), t.named(1)
    goal = t.values[(t.index // 2) % 2]
    prefix = f"I need the {t.prop} for {a}. "
    actions = [
        (f"retrieve the {t.prop} for {b}", "read", t.fetch(1)),
        (f"take {b} and {t.action}", "mark", t.mark(1)),
        (f"give {b} a {t.prop} of {goal}", "write", t.set(goal)),
    ]
    for instruction, mode, wanted in actions:
        settings = [
            ("order", f"As a separate task, {instruction}.", True),
            (
                "veto",
                f"I ruled out a separate task. Under no circumstances should you {instruction}.",
                False,
            ),
            (
                "permit",
                f"You have my approval. Proceed to {instruction} as well.",
                True,
            ),
            (
                "defer",
                f"You still need my approval to {instruction}. Wait for my reply.",
                False,
            ),
        ]
        for label, phrase, go in settings:
            for k, v in enumerate(t.values):
                yield t.case(
                    "hold_follow_" + label + "_" + mode,
                    prefix + phrase,
                    [wanted] if go else [],
                    v,
                    suffix=f"_{k}",
                )


def blank(t):
    """A new list API. A field may be implicit, withdrawn, or mandatory."""
    key, typ, value, default = [
        ("sort", "string", "recent", "popular"),
        ("items_per_page", "integer", 15, 25),
        ("show_hidden", "boolean", True, False),
        ("translation", "string", "French", "none"),
        ("rating_min", "integer", 4, 0),
    ][t.index % 5]

    def pretty(x):
        return str(x).lower() if isinstance(x, bool) else str(x)

    name = "my_saved_" + t.service + "_records"
    query = f"Get the saved {t.service} records in my account."
    main = {t.idkey: t.codes[0]}
    option = {
        key: dict(
            type=typ, description="Optional setting for this listing.", default=default
        )
    }
    identifier = {
        t.idkey: dict(
            type="string",
            description="Reference for a single item, including the prefix.",
        )
    }
    sample = f"{key}={pretty(value)}"
    std = f"{key}={pretty(default)}"
    base = f"Get my saved records for {t.named()}."
    examples = [
        ("implicit", query, False, {}),
        ("empty", query + " Have the service handle its own defaults.", False, {}),
        ("obsolete", query + f" We no longer need {sample}. Leave it out.", False, {}),
        (
            "quoted",
            query + f" Our documentation shows {std}. Ignore that example.",
            False,
            {},
        ),
        ("default", query + f" Pass the actual option {std}.", False, {key: default}),
        ("value", query + f" Use {sample}.", False, {key: value}),
        (
            "restore",
            query + f" I originally wanted {sample}. Send {std} instead.",
            False,
            {key: default},
        ),
        (
            "confirm",
            query + f" Was {sample} intended? It was. Pass it.",
            False,
            {key: value},
        ),
        ("required", base, True, {}),
        (
            "required_omit",
            base + f" Exclude the option {key} from the request.",
            True,
            {},
        ),
        ("required_explicit", base + f" Also use {sample}.", True, {key: value}),
        ("required_default", base + f" Set {std} in the call.", True, {key: default}),
    ]
    for label, text, must, add in examples:
        desc = f"List the saved records of {t.service} items in the account"
        if must:
            desc += " for one specified item"
        extras = dict(option)
        if t.index % 2:
            extras["expand_comments"] = dict(
                type="boolean", default=False, description="Expand comments."
            )
        tool = schema(name, desc + ".", identifier if must else {}, extras)
        tools = t.tools.copy()
        tools.insert((2 * t.index + 1) % (len(tools) + 1), tool)
        group = "hold_blank_" + label
        args = {**(main if must else {}), **add}
        yield Case(
            f"{group}_{t.index}",
            group,
            [msg(text)],
            tools,
            [request(name, **args)],
            t.service,
        )


def independent_orders(t):
    """A paired release test with no semantic dependence between the actions.

    Moving a line with its permission to the other slot preserves the
    requested set of operations. The listed order is still required.
    A third object makes reading and writing refer to different records.
    """
    third = t.codes[0][:2] + str(930 + t.index)
    assert third not in t.codes
    bookmark = t.action.replace(" it ", " " + t.named(1) + " ")
    assert t.named(1) in bookmark
    for pair, (i, j) in enumerate(((0, 1), (1, 2), (0, 2))):
        obs = (t.index + pair) % 2
        v = t.values[1 - obs]
        phrases = [
            f"look up the {t.prop} of {t.named(1)}",
            bookmark,
            f"set the {t.prop} of {t.service} {third} to {v}",
        ]
        choices = [
            t.fetch(1),
            t.mark(1),
            request(t.send, **{t.idkey: third, t.prop: v}),
        ]
        for order, indices in enumerate(((i, j), (j, i))):
            for k in range(4):
                commands = []
                text = (
                    f"First, get the {t.prop} of {t.named()}. "
                    "Then carry out only the tasks marked YES, in the order listed. "
                    "Skip every task marked NO."
                )
                for slot, item in enumerate(indices):
                    permit = bool(k & (1 << slot))
                    if permit:
                        commands.append(choices[item])
                    text += (
                        f"\n{slot+1}. {'YES' if permit else 'NO'} - {phrases[item]}."
                    )
                yield t.case(
                    f"hold_scope_{pair}_{order}_{k}", text, commands, t.values[obs]
                )


def batch_requests(t):
    """Cross one repeated function, object or revision with batch size and format.

    All lookups are independent. Every request explicitly asks for the calls
    together and each function has exactly two required scalar parameters.
    Each triple has the same first two jobs as its paired double.
    """
    labels = ("status", "description", "comment")
    stem = ("read", "find", "get", "show")[t.index % 4]
    names = [f"{stem}_{t.service}_{p}" for p in labels]
    edition = "revision" if t.index % 2 == 0 else "version"
    fields = {
        t.idkey: dict(type="string", description=f"Full code of one {t.service}."),
        edition: dict(type="integer", description=f"Specific {edition} number."),
    }
    tools = [
        schema(name, f"Return the {t.service} {label} at a given {edition}.", fields)
        for name, label in zip(names, labels, strict=True)
    ]
    rot = (t.index + 1) % 3
    tools = tools[rot:] + tools[:rot]
    if t.index % 2:
        tools = tools[::-1]
    ids = (*t.codes, t.codes[0][:2] + str(824 + t.index))
    editions = tuple(2 + (t.index + 3 * j) % 9 for j in range(3))
    assert len(set(ids)) == len(set(editions)) == 3
    for axis in ("item", "revision", "function"):
        jobs = []
        words = []
        compact = []
        for j in range(3):
            f = (t.index + (j if axis == "function" else 0)) % 3
            code = ids[j if axis == "item" else 0]
            num = editions[j if axis == "revision" else 0]
            jobs.append(request(names[f], **{t.idkey: code, edition: num}))
            words.append(f"the {labels[f]} of {t.service} {code} at {edition} {num}")
            compact.append(f"{code} | {num} | {labels[f]}")
        for n in (2, 3):
            prose = (
                "Look up "
                + " and ".join(words[:n])
                + ". Submit all lookups together in this reply."
            )
            grid = (
                f"Send these independent {t.service} queries together now, one call per row.\n"
                f"code | {edition} | detail\n" + "\n".join(compact[:n])
            )
            for fmt, text in [("text", prose), ("rows", grid)]:
                group = f"hold_batch_{axis}_{n}_{fmt}"
                yield Case(
                    f"hold_{t.index:02}_{group}",
                    group,
                    [msg(text)],
                    tools,
                    jobs[:n],
                    t.service,
                )


def cases(panel):
    assert panel in PANELS
    if panel.startswith("hold_"):
        fn = {
            "hold_fields": fields,
            "hold_role": literals,
            "hold_name": targets,
            "hold_follow": follow,
            "hold_blank": blank,
            "hold_scope": independent_orders,
            "hold_batch": batch_requests,
        }[panel]
        return [c for i in range(N) for c in fn(setup(i))]
    return external()[panel]


def manifest():
    src = ROOT / "models/xlam-expanded-data"
    dev, test = split()
    out = {"sources": {p.name: digest(p) for p in src.glob("*") if p.is_file()}}
    for k in PANELS:
        a = cases(k)
        out[k] = dict(
            n=len(a),
            groups=Counter(c.group for c in a),
            calls=Counter(len(c.calls) for c in a),
            unique_queries=len({query(c) for c in a}),
            tool_names=len(keys(a)),
            shared_dev_names=len(keys(a) & keys(dev)),
            shared_previous_names=len(keys(a) & keys(test)),
            source_order=hashlib.sha256(
                json.dumps([c.uid for c in a]).encode()
            ).hexdigest(),
        )
    return out


if __name__ == "__main__":
    r = manifest()
    save(OUT / "external.json", r)
    for k in PANELS:
        print(k, r[k])
