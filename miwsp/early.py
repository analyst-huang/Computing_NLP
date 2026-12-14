"""Do the earlier, more transferable reads afford better interventions?

Use a native sender from this layer (15.9), a later writer (18.11),
and the pullback of that later query as distinct candidate writes.
All scales are based on construction residuals.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import OUT, torch, model_at, save
from .focused import which, where, controls
from .geometry import groupmean, pairs, spectrum, conditional
from .decouple import rule, stats
from .bounded import apply
from .initial import ELIG, ELIG_DEV, OTHER
from .directions import natural_write, mean_difference, stored
from .screen import screen


@lru_cache(maxsize=4)
def location(i):
    t, b = where(i, "soft128")
    # Remove unintended earlier peaks in the final 8 tokens.
    plain, past = controls(i)
    yes, no = pairs(i)
    p = groupmean(yes + no)
    from .initial import outside

    keep = [z.mean(0) for z in yes + no]
    guards = outside(i) + list(plain) + [x for row in past for x in row]
    k = conditional(
        p, guards + [z - p for z in keep[:-1]], spectrum(i, "indirect"), "soft128"
    )
    return (t, b), (k, b)


def directions(m, i, full=False):
    table = {}
    for anchor in (
        ("centroid", "exceptions", "supported") if full else ("centroid", "exceptions")
    ):
        for how in (("raw", "soft128") if full else ("raw",)):
            inputs = which(m, i, how, anchor)
            for code, key in (
                ("d", "diverse"),
                ("o", "old"),
                ("l", "literal"),
                ("h", "head15_9"),
            ):
                if not full and code not in ("d", "o"):
                    continue
                w = inputs[key]
                for c, (t, b) in enumerate(location(i)):
                    if not full and not c:
                        continue
                    for h in ((0.2, 0.4, 0.6, 0.8) if full else (0.4, 0.6)):
                        name = f"early{i}{code}{how[0]}{anchor[0]}c{c}t{round(100*h)}"
                        table[name] = rule(w, t, b, h)
    return table


def vectors(m, i):
    a = m.model.layers[18]
    early = -natural_write(m, 15, 9, "head", ELIG)
    late = -natural_write(m, 18, 11, "head", ELIG)
    key = -natural_write(m, 18, 11, "ln1", ELIG)
    W = a.self_attn.q_proj.weight[128 * 11 : 128 * 12].float()
    via = (key @ W) * a.input_layernorm.weight.float()
    native = mean_difference(torch.cat([stored(s)[i]["post"] for s in ELIG]))
    return {
        tag: v * (native.norm() / v.norm())
        for tag, v in {"e": early, "l": late, "q": via}.items()
    }


def plans(m):
    table = {}
    for i in (15, 16):
        for k, z in directions(m, i).items():
            for via, r in vectors(m, i).items():
                for power in (2, 4):
                    tag = f"{k}{via}x{power}"
                    table[tag] = apply(m, i, z, r * power, tag)
    return table


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--screen", action="store_true")
    a = ap.parse_args()
    m = model_at()
    measures = {}
    for i in (15, 16):
        d = stats(i, directions(m, i, True))
        measures.update(d)
        save(OUT / "early-read.json", measures)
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
        for name in (f"early{i}drcc1t40", f"early{i}drec1t60", f"early{i}orec1t40"):
            print(
                name,
                [d[name][v]["q"] for v in keys],
                round(d[name]["bg_plain_reply"]["peak"], 4),
                flush=True,
            )
    if a.screen:
        screen(m, plans(m), ELIG_DEV + OTHER, "early-screen")
