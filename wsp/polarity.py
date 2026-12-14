"""Test response timing and whether comparison works when polarity reverses.

The prompts and schemas here do not contribute to any weight vector. Each
queried value occurs with both outcomes, including when that same value has
to be *absent*. Supplying a value too early fails a two-call request. The
independent analogue explicitly asks to issue both calls at once.
"""

from .probe import Case
from .workflows import schema
from .synthetic import msg, prior, request

ITEMS = [
    ("tram", "line", "Fern", "Peak"),
    ("script", "language", "Ruby", "Lua"),
    ("garden", "climate", "humid", "dry"),
    ("catalog", "locale", "en-GB", "it-IT"),
    ("solo", "instrument", "cello", "piano"),
    ("backdrop", "pattern", "tiled", "solid"),
    ("soundtrack", "mix", "stereo", "mono"),
    ("webpage", "typeface", "Georgia", "Impact"),
    ("stream", "resolution", "1080p", "720p"),
    ("postcard", "texture", "matte", "glossy"),
    ("meetup", "room", "Saffron", "Basil"),
    ("app", "theme", "light", "dark"),
    ("catalogue", "currency", "EUR", "JPY"),
    ("workshop", "topic", "gardening", "weaving"),
    ("boarding pass", "zone", "green", "purple"),
    ("font", "style", "oblique", "regular"),
]


def suite(label):
    lo = {"polarity_dev": 0, "polarity_hold": 8}[label]
    for i in range(lo, lo + 8):
        obj, prop, v, w = ITEMS[i]
        stem = obj.replace(" ", "_")
        who = ("ref", stem + "_key", "code", "id")[i % 4]
        rname = ("inspect_", "read_", "view_", "get_")[i % 4] + stem
        uname = ("set_", "choose_", "update_")[i % 3] + stem + "_" + prop
        aname = ("bookmark_", "star_")[i % 2] + stem
        bookmark = ("bookmark", "star")[i % 2]
        identity = {who: dict(type="string", description=f"Reference code of the {obj}.")}
        r = schema(rname, f"Look up the current {prop} of a {obj}.", identity)
        u = schema(
            uname,
            f"Change the {prop} for a {obj}.",
            {prop: dict(type="string", description=f"The literal new {prop}."), **identity},
        )
        a = schema(aname, f"{bookmark.capitalize()} a {obj} in my personal list.", identity)
        x, y = f"K{i+6}T", f"J{i+3}Q"
        tools = [r, u, a]
        tools = tools[i % 3 :] + tools[: i % 3]
        if i % 2:
            tools.reverse()
        query = request(rname, **{who: x})
        query2 = request(rname, **{who: y})
        set_y = request(uname, **{prop: v, who: y})
        action = request(aname, **{who: x})
        subject = f"{obj} {x}"
        left = f"Check the {prop} on {subject}"
        transfer = [
            f"Give {obj} {y} the same {prop} as {subject}. Fetch the original first.",
            f"{left} and use what you find to update {obj} {y} to match.",
            f"Can you find out which {prop} {subject} uses? Then copy it to {obj} {y}.",
            f"I need {obj} {y} to have {subject}'s {prop}. Get it and set it for me.",
        ][i % 4]
        first = [
            ("copy", transfer, [query]),
            (
                "explicit_pair",
                f"{left} and set {obj} {y}'s {prop} to {v}. Issue both calls now.",
                [query, set_y],
            ),
            (
                "read_pair",
                f"What is the {prop} of each of these two {obj}s, {x} and {y}? Request both together.",
                [query, query2],
            ),
            (
                "independent",
                f"{left} and also {bookmark} it. Submit both together, whatever the {prop} is.",
                [query, action],
            ),
        ]

        def emit(role, text, expected, answer=None, idx=""):
            messages = [msg(text)]
            if answer is not None:
                messages.extend(prior(query, {prop: answer}))
            return Case(f"logic_{i}_{role}_{idx}", role, messages, tools, expected, obj)

        for role, text, calls in first:
            yield emit(role, text, calls)
        yield emit("copy_ready", transfer, [set_y], v)
        yield emit("inspect_only", f"{left} for me please.", [], w)
        for invert in (False, True):
            for ix, expected in enumerate((v, w)):
                text = (
                    f"{left}. Unless its {prop} is {expected}, {bookmark} it. If it is {expected}, leave it alone."
                    if invert
                    else f"{left}. I'd like you to {bookmark} it in the specific case that its {prop} is {expected}. Otherwise leave it alone."
                )
                # Test a selected matched pair before lookup as well.
                if not ix:
                    yield emit("before_comparison", text, [query], idx=int(invert))
                for iy, obtained in enumerate((v, w)):
                    act = (iy == ix) != invert
                    role = ("unless" if invert else "when") + ("_act" if act else "_skip")
                    yield emit(role, text, [action] if act else [], obtained, idx=ix)
