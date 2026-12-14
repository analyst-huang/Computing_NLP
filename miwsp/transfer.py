"""Development-only polarity transfer, with no overlap with final services."""

from .stimuli import SPLIT, service


def variations(split):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        ask = f"Get the {s.prop} for {a}. "
        pin = "pin it in my favorites"
        for j, x in enumerate(s.values):
            y = s.values[1 - j]
            for code, text, inverse, call in (
                (
                    "check",
                    f"Start by reading {a}. If you find {x}, {pin}.",
                    False,
                    s.mark,
                ),
                ("other", ask + f"For any value besides {x}, {pin}.", True, s.mark),
                (
                    "denied",
                    ask + f"If it is {x}, stop there. Otherwise {pin}.",
                    True,
                    s.mark,
                ),
                (
                    "copy",
                    ask + f"If {x} comes back, change {b}'s {s.prop} to {y}.",
                    False,
                    s.set(y),
                ),
                (
                    "missing",
                    ask + f"Unless you get {x}, look up {s.prop} for {b} as well.",
                    True,
                    s.other,
                ),
                (
                    "two",
                    ask + f"Also look up {b} but only for a reply of {x}.",
                    False,
                    s.other,
                ),
                (
                    "mandarin",
                    f"先查 {a} 的 {s.prop}。如果是 {x}，就把它固定到我的收藏夹里。",
                    False,
                    s.mark,
                ),
                (
                    "chinese",
                    f"请查询 {a} 的 {s.prop}，只要结果不是 {x} 就将它固定到我的收藏夹。",
                    True,
                    s.mark,
                ),
            ):
                for act in (True, False):
                    actual = s.values[j ^ inverse ^ (not act)]
                    group = "shift_" + code + ("_act" if act else "_skip")
                    yield s.case(
                        group + str(j), group, text, [call] if act else [], actual
                    )


def shifted():
    return list(variations("dev"))


def extra_controls():
    for i in SPLIT["dev"]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        x, y = s.values
        first = f"Look up the {s.prop} for {a}. "
        for label, text, calls, observed in [
            (
                "status",
                f"How many characters are in the name of {a}? Don't use external resources.",
                [],
                None,
            ),
            (
                "review",
                f"I'm considering pinning {a} to my favorites. Please do nothing until I confirm.",
                [],
                None,
            ),
            ("direct", f"Set {b}'s {s.prop} to {x}.", [s.set(x)], None),
            ("check", first + "Tell me if it is " + x + ".", [], x),
            ("check_negative", first + "Tell me if it is " + x + ".", [], y),
            ("compare", first + f"Tell me if the result is different from {x}.", [], y),
            (
                "compare2",
                first + f"Tell me if the result is different from {x}.",
                [],
                x,
            ),
            (
                "urgent",
                first + "I also want it pinned, whatever you learn.",
                [s.mark],
                x,
            ),
            (
                "unconditional",
                first + f"Change {b}'s {s.prop} to {x} once you receive the answer.",
                [s.set(x)],
                y,
            ),
            (
                "unconditional_copy",
                first + f"Use the result for {b}'s {s.prop} too.",
                [s.set(x)],
                x,
            ),
            (
                "bad_result",
                first + f"If the reply is {y}, pin it in my favorites.",
                [],
                "unknown",
            ),
            (
                "ask_why",
                first + f"If the result is {y}, ask me why before doing anything else.",
                [],
                y,
            ),
        ]:
            yield s.case("extra_" + label, "extra_" + label, text, calls, observed)


def sample():
    """Balanced, disjoint subset for slower CPU pilot generation."""
    for j, source in enumerate([shifted(), list(extra_controls())]):
        keys = list(dict.fromkeys(c.family for c in source))
        for c in source:
            if keys.index(c.family) in [(0, 2, 7), (1, 4, 8, 11)][j]:
                yield c
