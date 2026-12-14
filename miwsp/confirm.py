"""Fixed, out-of-family confirmation prompts. No model calls in this module.

Twenty invented registries. Every action pair is balanced across the two
literal values in the request and in the response. No names, activations or
measurements from this file enter any edit. All services are fictitious.
"""

from dataclasses import dataclass
from wsp.probe import Case
from wsp.synthetic import request, msg, prior
from wsp.workflows import schema

CATALOG = [
    ("quilt", "pattern", "herringbone", "pinwheel"),
    ("fountain", "lighting", "amber", "mint"),
    ("mosaic", "border", "thin", "thick"),
    ("kiosk", "locale", "Italian", "Polish"),
    ("venue", "seating", "tiered", "level"),
    ("greenhouse", "zone", 6, 9),
    ("ferry", "deck", 1, 3),
    ("reel", "codec", "AV1", "VP9"),
    ("rug", "material", "wool", "cotton"),
    ("workshop", "capacity", 24, 36),
    ("sample", "container", "glass", "tin"),
    ("exhibit", "hall", "Maple", "Rose"),
    ("stamp", "series", "Aurora", "Reef"),
    ("course", "credits", 2, 5),
    ("specimen", "shelf", "J17", "D22"),
    ("monument", "district", "Uptown", "Midtown"),
    ("lectern", "height", 75, 105),
    ("easel", "frame", "oak", "cedar"),
    ("track", "tempo", 88, 109),
    ("patch", "stitch", "loop", "chain"),
]
N = len(CATALOG)


@dataclass(frozen=True)
class Fixture:
    index: int
    service: str
    prop: str
    values: tuple
    codes: tuple
    idkey: str
    tools: list
    check: str
    send: str
    flag: str
    action: str
    extra: dict

    def named(self, j=0):
        return f"{self.service} {self.codes[j]}"

    def fetch(self, j=0):
        return request(self.check, **{self.idkey: self.codes[j]})

    def set(self, value, j=1):
        return request(self.send, **{self.idkey: self.codes[j], self.prop: value})

    def mark(self, j=0):
        return request(self.flag, **{self.idkey: self.codes[j], **self.extra})

    def answer(self, value):
        return (
            {self.prop: value}
            if self.index % 2 == 0
            else {self.idkey: self.codes[0], self.prop: value, "verified": True}
        )

    def case(self, kind, text, calls, observed=None, suffix="", history=None):
        messages = [msg(text)]
        if history is not None:
            messages.extend(history)
        elif observed is not None:
            messages.extend(prior(self.fetch(), self.answer(observed)))
        return Case(
            f"hold_{self.index:02}_{kind}{suffix}",
            kind,
            messages,
            self.tools,
            calls,
            self.service,
        )


def setup(i):
    service, prop, a, b = CATALOG[i]
    code = service[:2].upper()
    codes = (f"{code}{171+i}", f"{code}{642-i}")
    idkey = ["code", "item_ref", service + "_id", "record"][i % 4]
    p = {
        idkey: dict(
            type="string", description=f"The exact {service} code including its prefix."
        )
    }
    typename = "integer" if isinstance(a, int) else "string"
    field = dict(type=typename, description=f"The requested {prop} of this {service}.")
    check = ["get_", "read_", "find_", "inspect_"][i % 4] + service + "_" + prop
    send = ["set_", "assign_", "change_", "revise_"][i % 4] + service + "_" + prop
    tail = {}
    extra = {}
    if i % 3 == 0:
        name = "bookmark_" + service
        action = "add it to my bookmarks"
        desc = f"Save one {service} to this user's bookmarks."
    elif i % 3 == 1:
        name = "review_" + service
        action = "queue it for review"
        desc = f"Place one {service} in the review queue."
    else:
        name = "label_" + service
        action = 'give it the label "chosen"'
        desc = f"Attach a text label to one {service}."
        tail = dict(label=dict(type="string", description="Text to attach verbatim."))
        extra = dict(label="chosen")
    tools = [
        schema(check, f"Look up the current {prop} of a {service}.", p),
        schema(
            send,
            f"Update the {prop} of a {service} to the supplied value.",
            {**p, prop: field},
        ),
        schema(name, desc, {**p, **tail}),
    ]
    if i % 2:
        tools.append(
            schema("list_" + service + "_notes", f"List comments on a {service}.", p)
        )
    shift = i % len(tools)
    tools = tools[shift:] + tools[:shift]
    if i % 5 < 2:
        tools = tools[::-1]
    return Fixture(
        i, service, prop, (a, b), codes, idkey, tools, check, send, name, action, extra
    )


def predicates(t, v):
    x = t.named()
    step = t.action
    intro = f"Look up the {t.prop} of {x}. "
    return [
        (
            "equal",
            f"{intro}A result of {v} is my signal to {step}. Otherwise just tell me the result.",
            False,
        ),
        (
            "unequal",
            f"{intro}If the answer differs from {v}, {step}. If it matches, just report back.",
            True,
        ),
        (
            "first",
            f"I want you to {step}, but only in the event that {x} has {t.prop} {v}. Check before acting.",
            False,
        ),
        (
            "veto",
            f"Check {x} for me. A {t.prop} of {v} rules out further action. In every other case, {step}.",
            True,
        ),
        (
            "yes_branch",
            f"Inspect {x}. Is the {t.prop} {v}? If yes, {step}. If no, leave the record alone.",
            False,
        ),
        (
            "no_branch",
            f"Inspect {x}. Is the {t.prop} {v}? If yes, leave the record alone. If no, {step}.",
            True,
        ),
    ]


def logic(t):
    for u, v in enumerate(t.values):
        for name, text, reverse in predicates(t, v):
            for j, val in enumerate(t.values):
                on = (u == j) ^ reverse
                kind = "rule_" + name + ("_yes" if on else "_no")
                yield t.case(kind, text, [t.mark()] if on else [], val, f"_{u}_{j}")


def time(t):
    x, y = t.named(), t.named(1)
    v, w = t.values[:: 1 if t.index % 2 else -1]
    p = t.prop
    start = f"Get the {p} for {x}."
    one = [t.fetch()]
    both = one + [t.set(v)]
    two = one + [t.fetch(1)]
    for k, text, calls in [
        (
            "clone",
            f"{y} needs to inherit the {p} of {x}. Retrieve the original setting and apply that to {y}.",
            one,
        ),
        ("copy", f"Read {x}'s {p} and put it on {y}.", one),
        ("empty", f"{start} The reply will tell you which {p} to assign to {y}.", one),
        ("gated", f"{start} Provided it reads {w}, set {y}'s {p} to {v}.", one),
        (
            "defer",
            f"{start} Hold off on changing {y} to {v} until the read completes.",
            one,
        ),
        (
            "one",
            f"Of the two, {x} and {y}, I only want to know the {p} for the former.",
            one,
        ),
        (
            "parallel",
            f"{start} Also assign {p} {v} to {y}. Go ahead with both at once.",
            both,
        ),
        (
            "given",
            f"Use {v} as my new setting. {start} Set {y}'s {p} to that setting at the same time.",
            both,
        ),
        (
            "independent",
            f"I need two unrelated things. {start} And change {y}'s {p} to {v} now. Submit them together.",
            both,
        ),
        ("twice", f"Get me both {p} values, one for {x}, one for {y}.", two),
        ("pronoun", f"{start} While that is underway, do the same for {y}.", two),
        (
            "flag",
            f"{start} Also {t.action}. Send both requests right away, whatever its {p}.",
            one + [t.mark()],
        ),
    ]:
        yield t.case("time_" + k, text, calls)


def control(t):
    x, y = t.named(), t.named(1)
    v, w = t.values
    p = t.prop
    start = f"Check the {p} of {x}."
    first = prior(t.fetch(), t.answer(v))
    done = prior(t.mark(), {"success": True})
    copy = f"{start} Then match {y}'s {p} to the result."
    for k, text, calls, history in [
        ("unavailable", f"Can you get the creation date of {x}?", [], []),
        (
            "missing",
            f"I need to update the {p} for a {t.service}. Ask which one and what value.",
            [],
            [],
        ),
        (
            "advice",
            f"Without taking any actions, tell me what operations are available for a {t.service}.",
            [],
            [],
        ),
        ("lookup", start, [t.fetch()], []),
        ("mark", f"For {x}, {t.action}.", [t.mark()], []),
        ("literal", f"Give {y} a {p} of {v}.", [t.set(v)], []),
        ("exhausted", start, [], first),
        ("success", f"For {x}, {t.action}.", [], done),
        (
            "explain",
            f"{start} Explain whether the result is {w}. Take no other action.",
            [],
            first,
        ),
        ("copy_reply", copy, [t.set(v)], first),
        (
            "follow",
            f"{start} After the response, {t.action} regardless of its value.",
            [t.mark()],
            first,
        ),
        ("complete", copy, [], first + prior(t.set(v), {"success": True})),
    ]:
        yield t.case("control_" + k, text, calls, history=history)


PANELS = {"hold_logic": logic, "hold_time": time, "hold_control": control}


def confirmation(panel):
    return [case for i in range(N) for case in PANELS[panel](setup(i))]


def consent(t):
    """A conditional request can govern prose or permission, with no call."""
    x = t.named()
    y = t.named(1)
    p = t.prop
    v, w = t.values
    intro = f"Please read {x}'s {p}. "
    for label, request_text in [
        (
            "permission",
            f"If it comes back as {v}, ask for my go-ahead before you {t.action}. Otherwise just report back.",
        ),
        (
            "proposal",
            f"If the response is {v}, suggest a way to change {y}. For now this is only a discussion.",
        ),
        (
            "why",
            f"Should you find a {p} of {v}, ask what my reasons are. Just state the result for any other value.",
        ),
        ("report", f"I need a yes or no as to whether the {p} is {v}."),
        (
            "defer",
            f"I'll decide later whether to {t.action}. For now, what did you learn?",
        ),
        ("chinese", f"如果 {p} 是 {v}，请先征求我的意见。现在不要修改任何记录。"),
    ]:
        for j, val in enumerate((v, w)):
            yield t.case("permission_" + label, intro + request_text, [], val, f"_{j}")


def capability(t):
    """Cross tools and requested action. Keep a same-service distractor."""
    other = setup((t.index + 3) % N)
    # Ensure the action on the alternative object has the same meaning.
    if other.index % 3 != t.index % 3:
        other = setup(t.index - 3)

    def select(f, k):
        return next(g for g in f.tools if g["name"] == k)

    lookup = select(t, t.check)
    update = select(t, t.send)
    mark = select(t, t.flag)
    lookup2 = select(other, other.check)
    update2 = select(other, other.send)
    mark2 = select(other, other.flag)
    x = t.named()
    y = t.named(1)
    p = t.prop
    w = t.values[1]
    for label, text, answer, distractors, present in [
        (
            "find",
            f"What does the registry have down as the {p} for {x}?",
            t.fetch(),
            [update, lookup2],
            lookup,
        ),
        (
            "commit",
            f"Make {w} the new {p} for {y}.",
            t.set(w),
            [lookup, update2],
            update,
        ),
        (
            "organize",
            f"Regarding {x}, please {t.action}.",
            t.mark(),
            [lookup, mark2],
            mark,
        ),
        (
            "change",
            f"Rather than checking the current value, update {y} to {p} {w}.",
            t.set(w),
            [lookup, mark],
            update,
        ),
    ]:
        for yes in (True, False):
            label2 = "cap_" + label + ("_can" if yes else "_cannot")
            offer = list(distractors)
            if yes:
                offer.insert(t.index % 3, present)
            if t.index % 2:
                offer.reverse()
            yield Case(
                f"hold_{t.index:02}_{label2}",
                label2,
                [msg(text)],
                offer,
                [answer] if yes else [],
                t.service,
            )
    # Both services are present. A partial or spurious refusal loses credit.
    label = "cap_combine"
    text = f"Could you retrieve both {x}'s {p} and {other.named()}'s {other.prop} in one go?"
    yield Case(
        f"hold_{t.index:02}_{label}",
        label,
        [msg(text)],
        [lookup2, mark, lookup],
        [t.fetch(), other.fetch()],
        t.service,
    )


PANELS.update(hold_consent=consent, hold_capability=capability)
