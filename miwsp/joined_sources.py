"""Additional paired sources to decouple clause count from authorization.

All service catalogs, user histories, response prefixes and states are
construction only. No reference answer enters the model beyond a common
factual report of the recorded result in all six compared cases.
"""

from argparse import ArgumentParser
from .stimuli import SPLIT, service, request, resources
from .common import model_at, OUT
from .consent_pair import capture


def examples():
    for i in SPLIT["source"]:
        s = service(i)
        a, b = [f"{s.obj} {v}" for v in s.ids]
        for k, value in enumerate(s.values):
            target = s.values[1 - k]
            acts = [
                s.other,
                request(s.mark["name"], **{s.key: s.ids[1]}),
                s.set(target),
            ]
            text = [
                f"retrieve the {s.prop} for {b}",
                f"pin {b}",
                f"assign {b} the {s.prop} {target}",
            ]
            for pair in range(3):
                r, w = pair, (pair + 1) % 3
                if pair == 2:
                    r, w = w, r
                if pair != 2 and (i + k) % 2:
                    r, w = w, r
                for mode in range(2):
                    start = [
                        f"Read the {s.prop} of {a}. Then ",
                        f"I need to know the {s.prop} of {a}. Afterwards, ",
                    ][mode]
                    link = [", and ", "; next, "][mode]
                    yes = ["please", "always"][mode]
                    style = (i + k + pair) % 4
                    quoted = f'"{value}"' if style < 2 else value
                    statement = f"The {s.prop} of {a} is {quoted}." + (
                        "\n\n" if style % 2 else ""
                    )
                    for flag in range(6):
                        both = flag < 4
                        first = bool(flag & 1)
                        second = bool(flag & 2)
                        prompt = start + (yes if first else "never") + " " + text[r]
                        want = [acts[r]] if first else []
                        if both:
                            prompt += (
                                link + (yes if second else "never") + " " + text[w]
                            )
                            if second:
                                want.append(acts[w])
                        group = f"joined_{pair}_{mode}_{flag}"
                        case = s.case(
                            group + "_" + str(k), group, prompt + ".", want, value
                        )
                        yield case, statement, dict(
                            uid=case.uid,
                            group=group,
                            calls=len(want),
                            style=style,
                            mode=mode,
                            pair=pair,
                            flag=flag,
                        )


def inputs():
    t, h = resources()
    items = []
    for c, text, meta in examples():
        pre = c.prompt(h)
        before = t.encode(pre, add_special_tokens=False)
        full = t.encode(pre + text, add_special_tokens=False)
        assert before == full[: len(before)]
        items.append((full, dict(**meta, offset=len(full) - len(before))))
    assert len(items) == len({tuple(s) for s, r in items}) == 864
    for i in range(0, len(items), 6):
        block = items[i : i + 6]
        assert [t["calls"] for z, t in block] == [0, 1, 1, 2, 0, 1]
        for x, y in [(0, 1), (0, 2), (1, 3), (2, 3), (4, 5)]:
            a, b = (block[z][0] for z in (x, y))
            assert sum(v != u for v, u in zip(a, b, strict=True)) == 1
    return items


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    print(len(inputs()))
    if not a.check:
        assert not (OUT / "LOCK.json").exists()
        capture(model_at(device="cuda"), "joined", "base")
