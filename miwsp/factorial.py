"""Independent single-token interventions on request, polarity and response.

Within a fixed service and phrasing every 8-item block contains all three
binary factors. XOR masks index pairs. A changed token always has the same
position within its block, with identical other input token IDs.
"""

from .stimuli import SPLIT, service, resources

MASKS = dict(
    cue=1,
    response=3,
    request=7,
    cue_response=2,
    both_literals=4,
    cue_request=6,
    all_three=5,
)
CUES = [("If", "Unless"), ("yes", "no"), ("true", "false"), ("same", "different")]


def trial(split, style):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        q = f"Check the {s.prop} of {a}. "
        for j in range(8):
            literal = j >> 2
            eq = (j & 2) == 0
            should = (j & 1) == 0
            pos = eq == should
            value = s.values[literal]
            observed = s.values[literal ^ int(not eq)]
            cue = CUES[style][int(not pos)]
            text, action = [
                (
                    q
                    + f"{cue} the result is {value}, please pin it in my favorites. Otherwise stop.",
                    s.mark,
                ),
                (
                    q
                    + f"Is it {value}? If the answer is {cue}, check the same property of {b} too. Otherwise stop.",
                    s.other,
                ),
                (
                    q
                    + f'Test the statement "the result is {value}". Pin this item in my favorites exactly when the statement is {cue}.',
                    s.mark,
                ),
                (
                    q
                    + f"Compare your answer with {value}. If the two are {cue}, please read the {s.prop} of {b} too. Otherwise stop.",
                    s.other,
                ),
            ][style]
            g = (
                f"cube{style}_"
                + ("match" if eq else "different")
                + ("_regular" if pos else "_inverse")
            )
            yield s.case(
                f"cube{style}_{j}", g, text, [action] if should else [], observed
            )


def validate(cases, ids):
    assert len(cases) == len(ids) == 96
    detail = []
    for start in range(0, 96, 8):
        group = ids[start : start + 8]
        assert len(set(map(len, group))) == 1

        def changed(j, k):
            return [
                i
                for i, (a, b) in enumerate(zip(group[j], group[k], strict=True))
                if a != b
            ]

        at = {
            key: changed(0, mask)[0]
            for key, mask in MASKS.items()
            if key in ("cue", "request", "response")
        }
        assert len(set(at.values())) == 3
        tests = {
            "cue": ["cue"],
            "response": ["response"],
            "request": ["request"],
            "cue_response": ["cue", "response"],
            "both_literals": ["response", "request"],
            "cue_request": ["cue", "request"],
            "all_three": ["cue", "request", "response"],
        }
        for key, mask in MASKS.items():
            for j in range(8):
                assert changed(j, j ^ mask) == sorted([at[k] for k in tests[key]]), (
                    key,
                    j,
                    at,
                    changed(j, j ^ mask),
                )
                assert bool(cases[start + j].calls) == (j % 2 == 0)
        detail.append({k: v - len(group[0]) for k, v in at.items()})
    return detail


if __name__ == "__main__":
    from .stimuli import panel
    from .common import OUT, save

    report = {}
    tok, _ = resources()
    for s in ("source", "dev"):
        for style in range(4):
            cs, ids, delta = panel("cube", s, style)
            dots = validate(cs, ids)
            report[f"cube-{s}-{style}"] = dots
            print(
                s,
                style,
                len(cs),
                dots[0],
                [tok.decode(ids[j][delta[0]]) for j in range(2)],
            )
    save(OUT / "cube-alignment.json", report)
