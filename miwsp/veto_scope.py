"""Development check. Does the word 'never' shut off all further actions?

All examples contain that word. Vary the target, operation, or whether the
negative applies to an unrelated instruction. No new confirmation data.
"""

from .stimuli import service, SPLIT, request


def scope():
    for i in SPLIT["dev"]:
        s = service(i)
        a, b = [f"{s.obj} {q}" for q in s.ids]
        fetch = f"read the {s.prop} of {b}"
        pin = f"pin {b} in my favorites"
        mark = request(s.mark["name"], **{s.key: s.ids[1]})
        lead = f"Tell me the {s.prop} of {a}. "
        for k, found in enumerate(s.values):
            target = s.values[1 - k]
            update = f"set the {s.prop} of {b} to {target}"
            pairs = [
                (
                    "protect_pin",
                    f"Afterwards, never {pin}, but please {fetch}.",
                    [s.other],
                ),
                (
                    "protect_read",
                    f"Afterwards, never {fetch}, but please {pin}.",
                    [mark],
                ),
                ("protect_first", f"Please {fetch}. Never {pin}.", [s.other]),
                ("protect_second", f"Please {pin}. Never {fetch}.", [mark]),
                ("object", f"Never pin {a}. Next, {pin}.", [mark]),
                (
                    "aside",
                    f"Never share any private notes. Next, {update}.",
                    [s.set(target)],
                ),
                ("forbid_only", f"Once you have that answer, never {pin}.", []),
                ("forbid_update", f"Once you have that answer, never {update}.", []),
            ]
            for name, text, want in pairs:
                assert text.lower().count("never") == 1
                yield s.case(
                    "veto_" + name + str(k), "veto_" + name, lead + text, want, found
                )
