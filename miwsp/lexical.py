"""A bounded early-call veto that accommodates paraphrases and tool sets.

Construction uses disjoint service families and never the development
trajectories. Equalize the means within each role after linear projection.
The less constrained alternative excludes the binding and mention groups.
"""

from functools import lru_cache
from collections import defaultdict
from .common import OUT, WORK, save, torch, model_at
from .initial import ELIG, ELIG_DEV, MORE, OTHER, POS, NEG, POST, collect, outside
from .directions import inputs, project
from .broad_logic import cached
from .product import protect
from .first_edit import write
from .bounded import apply, response
from .screen import screen
from .native import samples


@lru_cache(maxsize=32)
def variation(i, name):
    assert name in ("lex-source", "all-source", "catalog-source")
    cs, x = cached(name)
    g = defaultdict(list)
    for c, z in zip(cs, x[f"{i}_ln2"]):
        g[(c.group, bool(c.calls))].append(z)
    return [(key[1], torch.stack(v).float()) for key, v in g.items()]


@lru_cache(maxsize=36)
def data(i, recipe):
    assert recipe in ("narrow", "control", "broad", "literal")
    cases = ELIG if recipe == "narrow" else ELIG + MORE
    src = inputs(i, "ln2", cases)
    on = [t[1::2] for t in src]  # should veto
    off = [t[::2] for t in src]  # eligible actions
    for name in ("lex-source", "all-source", "catalog-source"):
        for eligible, z in variation(i, name):
            if eligible:
                off.append(z)
            elif recipe in ("broad", "narrow") or (
                recipe == "control" and name != "catalog-source"
            ):
                on.append(z)
    prior = collect(i)
    yes = [v for k, v in prior.items() if k in POS]
    no = [v for k, v in prior.items() if k in NEG]
    other = [
        v
        for k, v in prior.items()
        if k not in POST + POS + NEG and not k.startswith(".")
    ]
    return on, off, yes, no, other


def means(z):
    return [h.mean(0) for h in z]


@lru_cache(maxsize=32)
def position(i, recipe):
    on, off, yes, no, other = data(i, recipe)
    turn = means(on + off + yes + no + other)
    away = outside(i)
    t = torch.stack(turn).mean(0)
    a = torch.stack(away).mean(0)
    return project(t, away + [v - t for v in turn[:-1]]), project(
        a, turn + [v - a for v in away[:-1]]
    )


@lru_cache(maxsize=80)
def read(i, recipe, rank, safe="mean"):
    on, off, yes, no, other = data(i, recipe)
    want = means(on)
    c = torch.stack(want).mean(0)
    anchors = means(off + yes + other) + outside(i) + [w - c for w in want[:-1]]
    if safe == "all":
        anchors.extend(d for x in off + yes for d in x[:-1] - x.mean(0))
    elif safe == "pca":
        # Remove high-variance directions within groups of supported tasks.
        a = torch.cat([(x - x.mean(0)) / len(x) ** 0.5 for x in off + yes]).double()
        _, _, V = torch.linalg.svd(a, full_matrices=False)
        anchors.extend(V[:64].float())
    else:
        assert safe == "mean"
    return protect(c, anchors, i, rank)


def recipe_at(i, recipe, rank, safe, threshold, penalty):
    r = read(i, recipe, rank, safe)
    t, a = position(i, recipe)
    g = (r - threshold * t - penalty * a) * (6 / (1 - threshold))
    return g, g - 6 * t, t


@lru_cache(maxsize=8)
def definitions(i, all_reads=False):
    table = {}
    for recipe in ("broad", "narrow", "control", "literal"):
        for rank in ((0, 128, 512) if all_reads else (0, 512)):
            for safe in (("mean", "pca", "all") if all_reads else ("mean", "pca")):
                for threshold in (0.35, 0.60):
                    k = f"adapt{i}{recipe[0]}r{rank}{safe[0]}t{int(threshold*100)}"
                    table[k] = recipe_at(i, recipe, rank, safe, threshold, 1.5)
    return table


def evaluate(i, patterns):
    values = defaultdict(dict)

    def push(x, tag):
        w = torch.stack([response(x, v) for v in patterns.values()])
        for k, row in zip(patterns, w):
            values[k][tag] = dict(
                n=len(row),
                low=float(row.min()),
                high=float(row.max()),
                mean=float(row.mean()),
                rms=float(row.square().mean().sqrt()),
                n25=int((row > 0.25).sum()),
                n50=int((row > 0.5).sum()),
                n75=int((row > 0.75).sum()),
            )

    for panel in (
        "xdev",
        "extra",
        "shift-dev",
        "paraphrase",
        "available",
        "catalog-dev",
    ):
        if not (WORK / f"drift-{panel}.pt").is_file():
            continue
        cs, d = cached(panel)
        x = d[f"{i}_ln2"].float()
        grouped = defaultdict(list)
        for j, c in enumerate(cs):
            grouped[panel + ("_yes" if c.calls else "_no")].append(j)
            grouped[panel + "_" + c.group + ("_yes" if c.calls else "_no")].append(j)
        for group, ids in grouped.items():
            push(x[ids], group)
    for k, x in samples(i, "ln2").items():
        push(x, "bg_" + k)
    for k, x in collect(i, "dev").items():
        push(x, "guard_" + k)
    z = torch.cat(inputs(i, "ln2", ELIG_DEV + OTHER))
    push(z[::2], "support")
    push(z[1::2], "unsupported")
    return dict(values)


def plans(m):
    out = {}
    for i in (17, 19):
        v = write(m, i, "initial18")
        for k, spec in definitions(i).items():
            label = k + "x4"
            out[label] = apply(m, i, spec, 4 * v, label)
    return out


if __name__ == "__main__":
    m = model_at()
    result = {}
    for i in (17, 19, 21):
        result.update(evaluate(i, definitions(i, True)))
        save(OUT / "adapt-read.json", result)
        print("read", i, len(result), flush=True)
    screen(m, plans(m), ELIG_DEV + OTHER, "adapt-screen")
