"""Second transfer test of the eligibility reader: short arbitrary operation names.

Constrain the preactivation change to leave the prior fit/no-fit construction
contrasts invariant. Combine the extra affine constraints with those for
question-form field requests, or install them on just one layer.
"""

from functools import lru_cache
from .common import OUT, torch, model_at, save
from .field_start import original, constraints, data
from .geometry import spectrum, conditional
from .bounded import apply, response
from .broad_logic import cached


@lru_cache(maxsize=12)
def capture(i, which):
    tasks = "op_start_source" if which == "source" else "op_start"
    cases, d = cached(tasks)
    assert len(cases) == 96 and all(len(c.calls) == 1 for c in cases)
    return d[f"{i}_ln2"].float()


@lru_cache(maxsize=2)
def controls(i):
    pos, guard = constraints(i, "question")
    x = capture(i, "source")
    block = x.view(12, 8, -1).mean(1)
    pooled = x.mean(0)
    # Names and verbs are crossed in the construction domains only.
    # We balance the four rotations of the ID key within construction.
    keymeans = list(block.view(3, 4, -1).mean(0))
    bymeans = list(x.view(12, 8, -1).mean(0))
    wide, _ = constraints(i, "all")
    modes = {
        "direct": ([pooled], []),
        "perkey": (keymeans, []),
        "perverb": (list(block), []),
        "order": (bymeans, []),
        "combo": ([pooled] + pos, []),
        "combok": (keymeans + pos, []),
        "combov": (list(block) + pos, []),
        "wide": ([pooled] + wide, []),
        "widek": (keymeans + wide, []),
        "extra": ([pooled], pos),
    }
    out = {}
    for name, (acts, rest) in modes.items():
        p = torch.stack(acts).mean(0)
        other = guard + rest
        if name.startswith("wide"):
            # Here field0 is an activation instead of a null.
            other = guard[:-2]
        h = conditional(p, other + [v - p for v in acts[:-1]], spectrum(i), "soft512")
        assert (torch.stack(acts) @ h - 1).abs().max() < 0.001
        assert (torch.stack(other) @ h).abs().max() < 0.001
        out[name] = 6 * h
    return out


@lru_cache(maxsize=1)
def plans(m):
    programs = {}
    for i in (16, 19):
        (g, h, t), direction = original(m, i)
        for k, z in controls(i).items():
            for mul in (0.5, 1.0, 1.5, 2.0, 3.0, -1.0):
                code = "neg" if mul < 0 else str(round(mul * 10))
                key = f"brief{i}{k}{code}"
                programs[key] = apply(
                    m, i, (g - mul * z, h - mul * z, t), direction, key
                )
    return programs


def summarize(m, i):
    (g, h, t), v = original(m, i)
    cols = {"orig": g * 0, **controls(i)}
    states = {}
    for split in ("source", "dev"):
        states["opaque_" + split] = capture(i, split)
    for label, x in data("dev", i).items():
        states[label] = x
    for key in ("catalog-dev", "paraphrase", "available", "xdev"):
        a, d = cached(key)
        for on in (True, False):
            z = d[f"{i}_ln2"][
                [j for j, c in enumerate(a) if bool(c.calls) == on]
            ].float()
            if len(z):
                states[key + ("_act" if on else "_stop")] = z
    info = {}
    for k, x in states.items():
        items = {}
        for n, z in cols.items():
            d = response(x, (g - z, h - z, t))
            items[n] = dict(
                response=float(d.mean()),
                upper=float(d.max()),
                above=int((d > 0.2).sum()),
                signal=float((x @ g).mean()),
                change=float((x @ z).mean()),
                spread=float((x @ z).std()),
                above_at2=int((response(x, (g - 2 * z, h - 2 * z, t)) > 0.2).sum()),
            )
        info[k] = dict(n=len(x), gates=items)
    return info


if __name__ == "__main__":
    m = model_at()
    assert not (OUT / "LOCK.json").exists()
    report = {i: summarize(m, i) for i in (16, 19)}
    save(OUT / "short-intent.json", report)
    for i, g in report.items():
        for k in ("opaque_source", "opaque_dev", "xdev_act", "xdev_stop"):
            print(
                i,
                k,
                [(n, v["above"], v["above_at2"]) for n, v in g[k]["gates"].items()],
            )
