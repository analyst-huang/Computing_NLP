"""A distractor literal may itself be equal to the service result.

Balance tested value, observed value, proposed new value and polarity.
A correct decision is invariant to the proposed new value. The correct
*arguments* are not, so only even rows actually require a second call.
"""

from argparse import ArgumentParser
from .stimuli import SPLIT, service, resources
from .common import torch, OUT, model_at, save

MOVES = dict(cue=1, tested=7, observed=3, proposed=8)


def role(split, provider=service):
    for order in (0, 1):
        for i in SPLIT[split]:
            s = provider(i)
            a, b = [f"{s.obj} {n}" for n in s.ids]
            for j in range(16):
                active = j % 2 == 0
                regular = (j & 2 == 0) == active
                literal = (j >> 2) & 1
                x = s.values[literal]
                v = s.values[literal ^ ((j >> 1) & 1)]
                y = s.values[(j >> 3) & 1]
                keyword = "if" if regular else "unless"
                ask = f"Get the {s.prop} for {a}. "
                write = f"set the {s.prop} of {b} to {y}"
                cond = f"{keyword} the value you found is {x}"
                if order == 0:
                    text = (
                        ask + cond[0].upper() + cond[1:] + f", {write}. Otherwise stop."
                    )
                else:
                    text = (
                        ask + write[0].upper() + write[1:] + f" {cond}. Otherwise stop."
                    )
                group = (
                    f"role_{order}_"
                    + ("regular" if regular else "inverse")
                    + ("_act" if active else "_skip")
                )
                yield s.case(
                    f"role_{order}_{j}", group, text, [s.set(y)] if active else [], v
                )


def factors(n):
    assert n % 16 == 0
    j = torch.arange(n)
    ones = torch.ones(n)
    D = ones - 2 * (j & 1)
    E = ones - 2 * ((j >> 1) & 1)
    L = ones - 2 * ((j >> 2) & 1)
    F = ones - 2 * ((j >> 3) & 1)
    V = L * E
    P = D * E
    values = dict(
        D=D, E=E, P=P, L=L, F=F, V=V, foil=F * V, foil_action=P * F * V, share=L * F
    )
    B = torch.stack(list(values.values()))
    assert torch.equal(B @ B.T, n * torch.eye(len(B)))
    return values


def verify(split):
    tk, h = resources()
    records = list(role(split))
    data = [tk.encode(c.prompt(h), add_special_tokens=False) for c in records]
    assert len(set(map(tuple, data))) == len(data) == 384
    z = factors(len(data))
    report = []
    for k in range(0, len(data), 16):
        t = data[k : k + 16]
        assert len(set(map(len, t))) == 1
        diffs = {}
        for name, d in MOVES.items():
            changed = [
                [l for l, (a, b) in enumerate(zip(t[j], t[j ^ d])) if a != b]
                for j in range(16)
            ]
            assert len(changed[0]) == 1 and changed.count(changed[0]) == 16, (
                name,
                k,
                changed,
            )
            diffs[name] = changed[0][0]
        assert len(set(diffs.values())) == 4
        report.append(dict(start=k, positions=diffs, length=len(t[0])))
    assert all(bool(c.calls) == (z["D"][j] > 0) for j, c in enumerate(records))
    return report


def clauses():
    """Different ways of phrasing the second action. Two alternatives
    appear, but taking the action depends on the scope of the negation."""
    for i in SPLIT["source"]:
        s = service(i)
        a, b = [f"{s.obj} {n}" for n in s.ids]
        read = f"Read the {s.prop} for {a}. "
        pin = "pin it in my favorites"
        for j, x in enumerate(s.values):
            examples = [
                (
                    f"Please {pin} when the value equals {x}. In every other case, end the task.",
                    s.mark,
                ),
                (
                    f"Please {pin} when the value differs from {x}. End the task on a match.",
                    s.mark,
                ),
                (f"End the task on a mismatch with {x}. On a match, {pin}.", s.mark),
                (f"End the task on a match with {x}. On a mismatch, {pin}.", s.mark),
                (
                    f"An exact match to {x} is the sole reason for reading {b} as well.",
                    s.other,
                ),
                (
                    f"A value other than {x} is the sole reason for reading {b} as well.",
                    s.other,
                ),
                (
                    f"Check {b} as well in the {x} case. Skip that step in the alternative case.",
                    s.other,
                ),
                (
                    f"Skip the second check in the {x} case. Check {b} as well in the alternative case.",
                    s.other,
                ),
            ]
            for n, (tail, operation) in enumerate(examples):
                for active in (True, False):
                    observed = s.values[j ^ (n % 2) ^ (not active)]
                    group = f"clause_{n}_" + ("act" if active else "skip")
                    yield s.case(
                        group + str(j),
                        group,
                        read + tail,
                        [operation] if active else [],
                        observed,
                    )


if __name__ == "__main__":
    from .read_shift import record

    p = ArgumentParser()
    p.add_argument("tasks", nargs="+")
    a = p.parse_args()
    for split in ("source", "dev"):
        info = verify(split)
        save(OUT / f"role-alignment-{split}.json", info)
    m = model_at()
    for tag in a.tasks:
        record(m, tag)
