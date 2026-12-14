"""Check whether the eligibility read transfers beyond exact word overlap."""

from collections import defaultdict
from functools import lru_cache
from argparse import ArgumentParser
from .common import torch, OUT, save
from .directions import backgrounds, inputs, project, TIMING
from .logic import ALL
from .product import protect
from .native import samples
from .port import ELIG, ELIG_DEV

MORE = tuple(f"fit-source-{j}" for j in (2, 3, 4))
OTHER = tuple(x.replace("source", "dev") for x in MORE)
LABELS = ("start", "abstain")
NEG = ("swap_tool", "swap_query", "unrelated", "g_unavailable")
POS = (
    "direct",
    "reverse",
    "implicit",
    "parallel",
    "pair",
    "g_act",
    "g_lookup",
    "g_parallel",
    "g_read_both",
)
POST = ("finished", "follow", "next", "g_repeat", "g_next", "g_explicit", "g_stop")
OFF = ALL + TIMING + ("order-source-0", "scope-source-0")


@lru_cache(maxsize=24)
def collect(i, split="source"):
    z = backgrounds(split)
    index = defaultdict(list)
    x = z[i, "ln2"]
    for j, (_, group, role, _) in enumerate(z["info"]):
        name = group if role in LABELS else "." + role
        index[name].append(j)
    return {k: x[j].float() for k, j in index.items()}


def by_group(i, split, labels):
    data = collect(i, split)
    return [data[key].mean(0) for key in labels]


@lru_cache(maxsize=24)
def target(i, kind):
    tags = {
        "exact": ELIG,
        "binding": ELIG + MORE[:1],
        "mixed": ELIG + MORE,
        "old": (),
        "union": ELIG + MORE,
    }[kind]
    want, neutral = [], []
    for h in inputs(i, "ln2", tags):
        want.append(h[1::2].mean(0))
        neutral.append(h[::2].mean(0))
    if kind in ("old", "union"):
        want.extend(by_group(i, "source", NEG))
        neutral.extend(by_group(i, "source", POS))
    return want, neutral


@lru_cache(maxsize=12)
def outside(i):
    other = [h.mean(0) for h in inputs(i, "ln2", OFF)]
    rest = collect(i)
    other.extend([v.mean(0) for k, v in rest.items() if k.startswith(".") or k in POST])
    other.extend([v.mean(0) for k, v in samples(i, "ln2").items() if k != "pre"])
    return other


@lru_cache(maxsize=80)
def reader(i, kind, rank, safe):
    want, neutral = target(i, kind)
    prior = collect(i)
    extra = outside(i)
    if safe:
        extra = extra + [
            v.mean(0)
            for k, v in prior.items()
            if k not in NEG + POST and not k.startswith(".") and k not in POS
        ]
        if kind not in ("old", "union"):
            extra = extra + by_group(i, "source", POS)
    raw = torch.stack(want).mean(0)
    axes = neutral + [w - raw for w in want[:-1]] + extra
    return protect(raw, axes, i, rank)


@lru_cache(maxsize=36)
def selector(i, kind):
    want, neutral = target(i, kind)
    on = want + neutral
    if kind not in ("old", "union"):
        on += by_group(i, "source", POS + NEG)
    off = outside(i)
    t = torch.stack(on).mean(0)
    b = torch.stack(off).mean(0)
    return project(t, [w - t for w in on[:-1]] + off), project(
        b, [w - b for w in off[:-1]] + on
    )


def groups(i, more=False):
    for tag, x in zip(
        ELIG_DEV + (OTHER if more else ()),
        inputs(i, "ln2", ELIG_DEV + (OTHER if more else ())),
    ):
        yield tag + "_yes", x[::2]
        yield tag + "_no", x[1::2]
    previous = collect(i, "dev")
    for key, items in previous.items():
        yield key, items
    for label, x in samples(i, "ln2").items():
        yield "bg_" + label, x


def screen(i, more=False):
    measures = {}
    settings = {}
    for kind in (
        ("exact", "old", "binding", "mixed", "union") if more else ("exact", "old")
    ):
        settings[kind + "_initial"], settings[kind + "_other"] = selector(i, kind)
        for safe in (False, True):
            for rank in (0, 128, 512, 1024):
                k = reader(i, kind, rank, safe)
                settings[f"{kind}_b{rank}s{int(safe)}"] = k
    weights = torch.stack(list(settings.values())).T
    for k in settings:
        measures[k] = dict(norm=float(settings[k].norm()), response={})
    for key, x in groups(i, more):
        w = x.float() @ weights
        means = w.mean(0)
        sd = w.std(0, unbiased=False)
        hi = w.amax(0)
        lo = w.amin(0)
        for j, name in enumerate(settings):
            measures[name]["response"][key] = [
                len(x),
                float(means[j]),
                float(sd[j]),
                float(lo[j]),
                float(hi[j]),
                int((w[:, j] > 0.5).sum()),
                int((w[:, j] > 0.75).sum()),
            ]
    return measures


if __name__ == "__main__":
    arg = ArgumentParser()
    arg.add_argument("--more", action="store_true")
    more = arg.parse_args().more
    torch.set_num_threads(4)
    r = {}
    for i in (17, 19, 21, 24, 27, 16, 15):
        r[i] = screen(i, more)
        save(OUT / ("initial-" + ("expanded" if more else "first") + ".json"), r)
        print("Layer", i, "tested", len(r[i]), flush=True)
