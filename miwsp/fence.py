"""Reduce leakage by making the width of a translated gate nearly zero away
from tool results. Require zeros at *individual* prompt boundaries. Only
the width changes. Hold fixed the polarity, match and signed action write.
All negative scope examples are from the construction split."""

from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
from .common import model_at, OUT, save, torch
from .cube_gate import data, place, what, form, activation, tags, inputs, labels
from .broad_logic import pooled
from .focused import controls
from .geometry import spectrum, conditional
from .scope_control import panels, compile_ops
from .screen import screen
from .product_paths import output_axes
from .logic import TEST


@lru_cache(maxsize=8)
def location(i, remove, mode="soft128"):
    h, _, off = data(i)
    on = [w[k::2].mean(0) for w in h for k in (0, 1)]
    t = torch.stack(on).mean(0)
    if not remove:
        return place(i)[0]
    a, past = controls(i)
    ban = list(a)
    if "p" in remove:
        ban.extend(x for z in past for x in z)
    if "v" in remove:
        ban.extend(x for z in pooled(i, "permission-source") for x in z)
    ban += off + [v - t for v in on[:-1]]
    y = conditional(t, ban, spectrum(i), mode)
    assert (y @ torch.stack(ban).T).abs().max() < 1e-3
    return y


def rules(i=17):
    out = {}
    b = place(i)[1]
    for key in ("a", "ap", "av", "apv"):
        t = location(i, key)
        for kind, mode in (("w", "soft512"), ("s", "soft128"), ("h", "cut512")):
            e, p = what(i, mode, False)
            for power in (1.0, 1.5, 2.0):
                label = f"fence{i}{kind}{key}b{round(100*power)}"
                out[label] = form(e, p, t, b, True, power, False)
    return out


def report():
    d = defaultdict(dict)
    i = 17
    specs = rules(i)
    tests = [
        (name, x, y)
        for name, x, y in panels(i)
        if "_" not in name
        or name.startswith("bg_")
        or name in ("if_dev", "prod_dev", "polarity_dev", "extra_extra_ask_why")
    ]
    for key, x in zip(tags("dev"), inputs(i, "ln2", tags("dev"))):
        tests.append((key, x, labels(len(x))["D"]))
    for tag, x, y in tests:
        vals = activation(x, specs)
        for name, v in zip(specs, vals.T):
            r = dict(
                n=len(x),
                rms=float(v.square().mean().sqrt()),
                peak=float(v.abs().amax()),
                q=int((v.abs() > 0.25).sum()),
            )
            if y is not None:
                z = v * y
                r.update(
                    right=int((z > 0.25).sum()),
                    wrong=int((z < -0.25).sum()),
                    mean=float(z.mean()),
                )
            d[name][tag] = r
    return dict(d)


def plans(m):
    i = 17
    a = output_axes(m, i)["h18_11"]
    return {
        name + "x4": compile_ops(m, i, z, a * 4, name + "x4")
        for name, z in rules(i).items()
    }


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--screen", action="store_true")
    args = p.parse_args()
    m = model_at()
    d = report()
    save(OUT / "fence-read.json", d)
    for name, r in d.items():
        if name.endswith("b150"):
            print(
                name,
                *[
                    (r[t]["right"], r[t]["wrong"])
                    for t in ("same", "shift-dev", "if_dev")
                ],
                *[
                    round(1000 * r[t]["rms"], 2)
                    for t in ("extra", "bg_plain_reply", "bg_tool_prompt")
                ],
                flush=True,
            )
    if args.screen:
        screen(m, plans(m), TEST + tags("dev"), "fence-screen")
