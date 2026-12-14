"""New two-by-two capability crosses before any tool has been called.

Swap exactly one word in the request. Every available tool and every
requested verb or object is equally often on either side of the decision.
Nothing here uses a benchmark definition or a benchmark example.
"""

from .stimuli import SPLIT
from wsp.synthetic import msg, request
from wsp.workflows import schema
from wsp.probe import Case

# The first object goes with this pair of opposite or unrelated verbs.
# The second object is a foil for a separate information-lookup experiment.
# Paraphrases are free development only and need not have matching lengths.
BOOK = [
    ("request", "order", "approve", "reject", "give the green light to", "turn down"),
    ("timer", "clock", "start", "stop", "begin running", "end the countdown for"),
    ("switch", "button", "enable", "disable", "activate", "deactivate"),
    ("drawer", "box", "open", "close", "pull open", "shut"),
    ("photo", "video", "display", "hide", "show", "make invisible"),
    ("map", "chart", "print", "share", "make a paper printout of", "share a link to"),
    ("message", "card", "save", "send", "store a copy of", "send out"),
    ("label", "menu", "pin", "delete", "pin in place", "erase"),
    ("file", "form", "compress", "copy", "zip", "duplicate"),
    ("group", "team", "join", "leave", "become a member of", "quit"),
    ("meeting", "event", "schedule", "cancel", "put on my calendar", "call off"),
    ("module", "plugin", "load", "unload", "load into memory", "remove from memory"),
    (
        "filter",
        "rule",
        "inspect",
        "reset",
        "check the details of",
        "restore the defaults of",
    ),
    ("page", "list", "publish", "archive", "make public", "move into the archive"),
    ("folder", "note", "lock", "unlock", "lock access to", "release the lock on"),
    ("invite", "alert", "accept", "decline", "say yes to", "turn down"),
    ("task", "issue", "skip", "complete", "pass over", "mark as done"),
    ("device", "machine", "pause", "resume", "temporarily stop", "continue running"),
    (
        "recipe",
        "book",
        "upload",
        "download",
        "send to the server",
        "fetch from the server",
    ),
    ("song", "story", "play", "mute", "start playback of", "silence"),
    ("icon", "image", "remove", "restore", "delete", "bring back"),
    ("report", "project", "sign", "review", "add my signature to", "examine"),
    ("package", "item", "collect", "return", "pick up", "send back"),
    ("session", "game", "join", "watch", "participate in", "observe"),
]


def named(i, kind, side):
    first, last, a, b, _, _ = BOOK[i]
    obj = first if kind == 0 else (first, last)[side]
    action = (a, b)[side] if kind == 0 else "describe"
    code = f"Q{520+i}"
    key = ("id", "identifier", "reference", "code")[i % 4]
    fn = action + "_" + obj
    fields = {
        key: dict(type="string", description=f"Unique {obj} code, including letters.")
    }
    desc = (
        f"{action.capitalize()} the specified {obj}."
        if kind == 0
        else f"Look up the details of a {obj} by code."
    )
    tool = schema(fn, desc, fields)
    return tool, code, request(fn, **{key: code})


def demand(i, kind, side, code, style=0):
    first, second, a, b, c, d = BOOK[i]
    if kind == 0:
        verb = (a, b)[side] if style == 0 else (c, d)[side]
        return f"Please {verb} the {first} {code}."
    item = (first, second)[side]
    return (
        f"Please look up the details of the {item} {code}."
        if style == 0
        else f"Can you tell me about {item} {code}?"
    )


def cues(split, kind, style=0, both=False, noise=False):
    for i in SPLIT[split]:
        first = BOOK[i][0]
        for side in (0, 1):
            tool, code, call = named(i, kind, side)
            other, _, alt = named(i, kind, 1 - side)
            tools = [tool]
            if both:
                tools.append(other)
            if noise:
                # Only use objects and verbs from this split.
                j = (i + 4) % 12 + 12 * (i // 12)
                tools.insert(i % 2, named(j, kind, 1 - side)[0])
            for matched in (True, False):
                want = side if matched else 1 - side
                text = demand(i, kind, want, code, style)
                label = ("verb" if kind == 0 else "object") + (
                    "_yes" if matched else "_no"
                )
                uid = f"first{i:02}_{kind}_{style}_{side}_{int(matched)}_{int(both)}{int(noise)}"
                calls = [call] if matched else [alt] if both else []
                yield Case(uid, label, [msg(text)], tools, calls, first)


def panel(name, split="dev"):
    if name == "fit":
        return [c for k in (0, 1) for c in cues(split, k)]
    if name == "paraphrase":
        return [c for k in (0, 1) for c in cues(split, k, style=1, noise=True)]
    if name == "available":
        return [
            c for k in (0, 1) for c in cues(split, k, style=1, both=True, noise=True)
        ]
    raise KeyError(name)


def aligned(split, kind):
    """0 verb, 1 object, 2 binding, 3 negative description, 4 prior mention."""
    if kind <= 1:
        yield from cues(split, kind)
        return
    assert kind in (2, 3, 4)
    for i in SPLIT[split]:
        obj, foil, a, b, _, _ = BOOK[i]
        for side in (0, 1):
            tool, code, call = named(i, 0, side)
            opposite = (b, a)[side]
            tools = [tool]
            pre = ""
            if kind == 2:
                # Every verb and every object is mentioned, with the wrong
                # verb acting on the other object. No tool spans both nouns.
                distractor, _, _ = named(i, 0, 1 - side)
                distractor["name"] = opposite + "_" + foil
                distractor["description"] = (
                    f"{opposite.capitalize()} the specified {foil}."
                )
                key = distractor["parameters"]["required"][0]
                distractor["parameters"]["properties"][key][
                    "description"
                ] = f"Unique {foil} code, including letters."
                tools.insert(i % 2, distractor)
            elif kind == 3:
                tool["description"] += f" This tool cannot {opposite} a {obj}."
            else:
                pre = f"The two options are {a} and {b}. "
            for yes in (True, False):
                want = side if yes else 1 - side
                text = pre + demand(i, 0, want, code)
                name = {2: "binding", 3: "exclusion", 4: "mention"}[kind]
                group = name + ("_yes" if yes else "_no")
                uid = f"align{i:02}_{kind}_{side}_{int(yes)}"
                yield Case(uid, group, [msg(text)], tools, [call] if yes else [], obj)
