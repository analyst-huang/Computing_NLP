"""Counterfactual check on a second-order, turn-specific edit.

Restrict the location read to exclude the precisely matched end of a
non-tool prefix, and the neighboring positions before the tool boundary.
Keep the association read independent. Compare fixing just its common
supported centroid with protecting each type of supported use separately.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import model_at, torch, save, OUT
from .geometry import axes, groupmean, pairs, many, conditional, spectrum
from .native import extra, middle
from .initial import POS, NEG, POST, collect, outside, ELIG_DEV, OTHER
from .lexical import means
from .decouple import stats, rule, DIRECTIONS
from .first_edit import write
from .bounded import apply
from .screen import screen


@lru_cache(maxsize=10)
def controls(i):
    bank = extra() if (i, "ln2") in extra() else middle()
    kind = bank["kind"]
    x = bank[i, "ln2"]
    plain = [
        j
        for j in range(1, len(kind))
        if kind[j] == "plain_reply" and kind[j - 1] == "plain_prompt"
    ]
    tool = [
        j
        for j in range(1, len(kind))
        if kind[j] == "tool_reply" and kind[j - 1] == "tool_prompt"
    ]
    from .background import PLAIN

    assert len(plain) == len(PLAIN)
    earlier = [x[[j - k for j in tool]].float() for k in range(1, 9)]
    return x[plain].float(), earlier


@lru_cache(maxsize=12)
def where(i, mode):
    yes, no = pairs(i)
    prior = collect(i)
    other = [
        x
        for k, x in prior.items()
        if k not in POS + NEG + POST and not k.startswith(".")
    ]
    on = means(yes + no + other)
    bg = list(outside(i))
    plain, earlier = controls(i)
    locations = bg + list(plain) + means(earlier)
    t = torch.stack(on).mean(0)
    u = torch.stack(bg).mean(0)
    spec = spectrum(i, "indirect")
    p = conditional(t, locations + [z - t for z in on[:-1]], spec, mode)
    b = conditional(u, on + [z - u for z in bg[:-1]], spec, "raw")
    return p, b


@lru_cache(maxsize=18)
def which(m, i, mode, anchor):
    yes, no = pairs(i)
    d = dict(axes(m, i))
    ref = groupmean(no[:2]) - groupmean(yes[:2])
    guard = list(outside(i))
    if anchor == "centroid":
        guard += [groupmean(yes)]
    elif anchor == "supported":
        guard += means(yes)
    elif anchor == "exceptions":
        # Include only the extra paraphrases and multi-tool requests.
        guard += [groupmean(yes[: 5 + len(POS)])] + means(yes[5 + len(POS) :])
    else:
        raise KeyError(anchor)
    v = many(list(d.values()), guard, spectrum(i), mode)
    return {key: w / (w @ ref) for key, w in zip(d, v) if w @ ref > 0.005}


def generate(m, i, full=False):
    defs = {}
    for mode in (("soft128", "soft512", "cut512") if full else ("soft128",)):
        p, b = where(i, mode)
        m1 = {"soft128": "s", "soft512": "w", "cut512": "h"}[mode]
        for inner in ("raw", "soft128"):
            for style in (
                ("centroid", "exceptions", "supported")
                if full
                else ("exceptions", "supported")
            ):
                d = which(m, i, inner, style)
                for code, key in DIRECTIONS.items():
                    if key not in d:
                        continue
                    if not full and code not in ("c", "m", "h"):
                        continue
                    for threshold in ((0.2, 0.4, 0.6) if full else (0.2, 0.4)):
                        label = f"foc{i}{code}{inner[0]}{m1}{style[0]}t{round(100*threshold)}"
                        defs[label] = rule(d[key], p, b, threshold)
    return defs


def plans(m):
    table = {}
    for i in (19, 21):
        vec = write(m, i, "initial18")
        for a, definition in generate(m, i).items():
            label = a + "x4"
            table[label] = apply(m, i, definition, vec * 4, label)
    return table


def detail(i):
    rec = {}
    x, earlier = controls(i)
    for mode in ("raw", "soft128", "soft512", "cut512"):
        p, b = where(i, mode)
        rec[mode] = dict(
            norm=float(p.norm()),
            plain_max=float((x @ p).abs().max()),
            max_mean=float((torch.stack(means(earlier)) @ p).abs().max()),
            before_rms=[float((z @ p).square().mean().sqrt()) for z in earlier],
            before_max=[float((z @ p).abs().max()) for z in earlier],
        )
    return rec


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[19, 21, 17, 24, 27])
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    m = model_at()
    data, locations = {}, {}
    for i in a.layers:
        locations[i] = detail(i)
        save(OUT / "focus-position.json", locations)
        measures = stats(i, generate(m, i, True))
        data.update(measures)
        save(OUT / "focused-read.json", data)
        keys = [
            "xdev_no_opened",
            "xdev_yes_opened",
            "support",
            "unsupported",
            "available_yes",
            "paraphrase_yes",
            "condition",
            "extra",
        ]
        for name in [f"foc{i}{k}t40" for k in ("mrse", "crss", "hrss", "msss")]:
            print(
                name,
                [data[name][v]["q"] for v in keys],
                round(data[name]["bg_plain_reply"]["peak"], 4),
                flush=True,
            )
    if a.screen:
        screen(m, plans(m), ELIG_DEV + OTHER, "focused-screen")
