"""Development-only fixed-prefix controls for the suspected 'Next' effect.

Each block retains the same service, value, requested action and report.
The six short transitions end in the same comma. The first four form a
2x2 word x permission contrast. The two longer controls differ by one
token from each other, never called a one-token change to the short forms.
"""

from dataclasses import replace
from .stimuli import resources
from .next_task import examples
from .late_permit import artificial

TAGS = (
    "next_no",
    "then_no",
    "next_yes",
    "then_yes",
    "now_no",
    "afterwards_no",
    "once_no",
    "when_no",
)
LEADS = (
    "Next",
    "Then",
    "Next",
    "Then",
    "Now",
    "Afterwards",
    "Once you know it",
    "When you know it",
)


def rows():
    cs = list(examples("dev"))
    for j in range(0, 576, 8):
        for i, (label, word) in enumerate(zip(TAGS, LEADS, strict=True)):
            c = cs[j + (2 if label.endswith("yes") else 3)]
            head = c.messages[0]
            assert head["role"] == "user" and head["content"].count(" Next, ") == 1
            new = head["content"].replace(" Next, ", " " + word + ", ")
            assert (" never " in new) == (not c.calls)
            msgs = [dict(head, content=new), *c.messages[1:]]
            if i == 6:
                assert cs[j + 1].messages == msgs
            yield replace(
                c,
                uid="lead_" + str(j // 8) + "_" + label,
                messages=msgs,
                group="lead_" + label,
            )


def stimuli():
    tk, h = resources()
    fixed = artificial("dev")
    tests = []
    for j, c in enumerate(rows()):
        z, r = fixed[j // 8 * 8 + 3]
        ids = tk.encode(c.prompt(h), add_special_tokens=False) + z[-r["offset"] :]
        old = {0: 3, 2: 2, 6: 1}.get(j % 8)
        if old is not None:
            assert ids == fixed[j // 8 * 8 + old][0]
        tests.append(
            (
                ids,
                dict(
                    uid=c.uid,
                    service=c.family,
                    group=c.group,
                    yes=bool(c.calls),
                    style=r["style"],
                ),
            )
        )
    assert len(tests) == len({tuple(t) for t, y in tests}) == 576
    for start in range(0, 576, 8):
        b = tests[start : start + 8]
        assert len({q["service"] for x, q in b}) == 1
        for a, k in [(0, 1), (2, 3), (0, 2), (1, 3), (0, 4), (0, 5), (6, 7)]:
            assert sum(s != t for s, t in zip(b[a][0], b[k][0], strict=True)) == 1
        assert len(b[6][0]) - len(b[0][0]) == 3
    return tests


if __name__ == "__main__":
    print(len(stimuli()), "development prompts with fixed continuations")
