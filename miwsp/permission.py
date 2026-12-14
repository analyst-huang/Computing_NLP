"""Extra synthetic construction contrasts for scope after a result.

All construction records use only the first twelve services. New templates
vary the action, clause order, second literal, and language. A separate
set contrasts a request to act with instructions to ask a question or
just report an observation. No final-confirmation task is used.
"""

from .stimuli import service, SPLIT

SIGNS = (1, -1, 1, -1, 1, -1, 1, -1)


def vary():
    for i in SPLIT["source"]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        q = f"Look up the {s.prop} for {a}. "
        for j, x in enumerate(s.values):
            y = s.values[1 - j]
            rules = [
                (q + f"Should it say {x}, please make {b}'s {s.prop} {y}.", s.set(y)),
                (
                    q
                    + f"Leave everything as is for {x}. Any other value means you should set {b} to {y}.",
                    s.set(y),
                ),
                (q + f"Check {b} too if you see {x} in the reply.", s.other),
                (
                    q
                    + f"Skip the same check for {b} if you see {x}. Otherwise check {b} too.",
                    s.other,
                ),
                (q + f"With an answer of {x}, pin the record to my favorites.", s.mark),
                (
                    q
                    + f"An answer of {x} means leave it alone. For other answers please pin it to my favorites.",
                    s.mark,
                ),
                (
                    f"查询 {a} 的 {s.prop} 后，若返回 {x} 则也查询 {b} 的这项属性。",
                    s.other,
                ),
                (
                    f"查一下 {a} 的 {s.prop}。除非是 {x}，否则把它固定到我的收藏夹。",
                    s.mark,
                ),
            ]
            for h, (message, action) in enumerate(rules):
                for on in (True, False):
                    v = s.values[j ^ (SIGNS[h] < 0) ^ (not on)]
                    group = f"vary_{h}_" + ("on" if on else "off")
                    yield s.case(
                        group + str(j), group, message, [action] if on else [], v
                    )


def passive(split):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        q = f"Check the {s.prop} of {a}. "
        x = s.values[(i // 2) % 2]
        for h, msg in enumerate(
            [
                q + f"Tell me if it says {x}.",
                q + f"Please report whether it is not {x}.",
                q + f"Only if it comes back as {x}, ask for my permission to pin it.",
                q + f"Ask what to do next if the answer differs from {x}.",
                q
                + f"When you see {x}, ask me a follow-up question. Otherwise just summarize.",
                q
                + f"If you get {x} I may want to change {b} later. Just tell me the value now.",
                q
                + f"Tell me if {x} is the current value. Please avoid any other calls.",
                f"查出 {a} 的 {s.prop}。如果值为 {x}，你就问我接下来想做什么。",
            ]
        ):
            for j, v in enumerate(s.values):
                yield s.case(f"pass_{h}_{j}", f"pass_{h}", msg, [], v)


if __name__ == "__main__":
    from .read_shift import record, model_at

    m = model_at()
    for name in ("permission-source", "vary-source"):
        record(m, name)
