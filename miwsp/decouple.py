"""Put background suppression on *where* the edit may write.

The two rows share the same semantic detector D. The difference of the
gates is proportional to a separate turn-start detector T. With a shared
up-projection T this yields a bounded response <= 1.11 T^2 at every
position in real arithmetic, even for very large D. Check the actual
BF16 realizations separately, including replacement of existing neurons.
"""

from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
from .common import model_at, torch, OUT, WORK, save
from .geometry import pairs, groupmean, axes, spectrum, conditional, many, panels
from .lexical import means
from .initial import collect, POS, NEG, POST, outside, ELIG_DEV, OTHER
from .bounded import apply
from .first_edit import write
from .screen import screen
from .native import samples
from .directions import inputs
from .broad_logic import cached
from .logic import TEST


@lru_cache(maxsize=16)
def position(i, mode):
    yes, no = pairs(i)
    prior = collect(i)
    extra = [
        x
        for k, x in prior.items()
        if k not in POS + NEG + POST and not k.startswith(".")
    ]
    on = means(yes + no + extra)
    bg = outside(i)
    t = torch.stack(on).mean(0)
    u = torch.stack(bg).mean(0)
    spec = spectrum(i, "indirect")
    # The role means are distinct from the unlabelled background spectrum.
    p = conditional(t, bg + [z - t for z in on[:-1]], spec, mode)
    q = conditional(u, on + [z - u for z in bg[:-1]], spec, "raw")
    return p, q


@lru_cache(maxsize=8)
def read(m, i, mode):
    yes, no = pairs(i)
    d = dict(axes(m, i))
    guard = outside(i) + [groupmean(yes)]
    specs = spectrum(i)
    v = many(list(d.values()), guard, specs, mode)
    # Unit target on the mean of the two literal pairs. Use exactly
    # the same reference scale for the other natural directions as well.
    base = groupmean(no[:2]) - groupmean(yes[:2])
    result = {}
    for key, w in zip(d, v):
        a = w @ base
        if a > 0.005:
            result[key] = w / a
    return result


def rule(r, p, q, c, offset=1):
    # Translated ramps start at c and c+0.5 on a typical initial state.
    g = (r - c * p - offset * q) * 12
    return g, g - 6 * p, p


DIRECTIONS = {
    "m": "mention",
    "d": "diverse",
    "c": "combo",
    "o": "old",
    "h": "head17_1",
    "l": "literal",
}


def generate(m, i, full=False):
    table = {}
    for how in (("raw", "soft128", "cut512") if full else ("raw", "soft128")):
        d = read(m, i, how)
        for mode in (("raw", "cut512", "soft128", "soft512") if full else ("soft128",)):
            p, q = position(i, mode)
            first = {"raw": "r", "soft128": "s", "cut512": "h"}[how]
            second = {"raw": "r", "cut512": "h", "soft128": "s", "soft512": "w"}[mode]
            for char, key in DIRECTIONS.items():
                if key not in d:
                    continue
                if not full and char in ("o", "l"):
                    continue
                for threshold in ((0.2, 0.4, 0.6) if full else (0.2, 0.4)):
                    name = f"sep{i}{char}{first}{second}t{round(100*threshold)}"
                    table[name] = rule(d[key], p, q, threshold)
    return table


def plans(m):
    result = {}
    for i in (19, 21):
        w = write(m, i, "initial18")
        specs = generate(m, i)
        for key, spec in specs.items():
            for strength in (2, 4):
                name = key + f"x{strength}"
                result[name] = apply(m, i, spec, w * strength, name)
    return result


def observations(i):
    for panel, x, neg, issued, margin in panels(i):
        if issued is not None and panel != "extra":
            for role, mask in (("yes", ~neg), ("no", neg)):
                if mask.any():
                    yield panel + "_" + role, x[mask]
                    if panel == "xdev":
                        yield panel + "_" + role + "_opened", x[mask & issued]
                        yield panel + "_" + role + "_near", x[
                            mask & issued & (margin <= 6)
                        ]
        elif panel == "extra":
            yield panel, x
    z = torch.cat(inputs(i, "ln2", ELIG_DEV + OTHER))
    yield "support", z[::2]
    yield "unsupported", z[1::2]
    for k, x in samples(i, "ln2").items():
        yield "bg_" + k, x.float()
    yield "condition", torch.cat(inputs(i, "ln2", TEST))
    for key in ("if_dev", "prod_dev", "polarity_dev", "shift-dev"):
        if (WORK / f"drift-{key}.pt").exists():
            _, data = cached(key)
            yield key, data[f"{i}_ln2"].float()


def stats(i, defs):
    g, h, t = [torch.stack(z).T.contiguous() for z in zip(*defs.values())]
    import torch.nn.functional as F

    result = defaultdict(dict)
    for panel, x in observations(i):
        a = x @ g
        b = x @ h
        turn = x @ t
        p = (F.silu(a) - F.silu(b)) * turn / F.silu(torch.tensor(6.0))
        assert (p.abs() <= 1.11 * turn.square() + 0.0002).all()
        vals = dict(
            n=[len(x)] * p.shape[1],
            q=(p > 0.25).sum(0).tolist(),
            half=(p > 0.5).sum(0).tolist(),
            high=(p > 0.9).sum(0).tolist(),
            mean=p.mean(0).tolist(),
            rms=p.square().mean(0).sqrt().tolist(),
            peak=p.abs().max(0).values.tolist(),
            p_rms=turn.square().mean(0).sqrt().tolist(),
            p_mean=turn.mean(0).tolist(),
            p_max=turn.abs().max(0).values.tolist(),
            gate=a.abs().max(0).values.tolist(),
        )
        for j, name in enumerate(defs):
            result[name][panel] = {k: v[j] for k, v in vals.items()}
    return dict(result)


def main():
    ap = ArgumentParser()
    ap.add_argument("--layers", nargs="+", type=int, default=[19, 21, 17, 24, 27])
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    m = model_at()
    if a.read or not a.screen:
        report = {}
        for i in a.layers:
            z = stats(i, generate(m, i, True))
            report.update(z)
            save(OUT / "separated-read.json", report)
            for k in (f"sep{i}mrst40", f"sep{i}crst40", f"sep{i}dsst40"):
                print(
                    k,
                    [
                        (v, z[k][v]["q"], z[k][v]["n"], round(z[k][v]["rms"], 3))
                        for v in (
                            "xdev_no_opened",
                            "xdev_yes_opened",
                            "support",
                            "unsupported",
                            "available_yes",
                            "bg_plain_reply",
                        )
                    ],
                    flush=True,
                )
    if a.screen:
        screen(m, plans(m), ELIG_DEV + OTHER, "separated-screen")


if __name__ == "__main__":
    main()
