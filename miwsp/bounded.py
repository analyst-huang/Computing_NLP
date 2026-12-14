"""Bound a tool-eligibility signal outside its intended role.

Use two translated SiLU gates with opposite write columns, both multiplied
by a shared turn-start read. Outside that position the gates coincide up
to this read, giving second-order suppression in exact arithmetic.
"""

import torch.nn.functional as F
from collections import defaultdict
from .common import model_at, torch, OUT, WORK, save
from .initial import reader, selector, ELIG_DEV, OTHER, groups
from .first_edit import available, write
from .round8 import set_cell
from .screen import screen


def factors(i, kind, rank=0, threshold=0.5, mode="bound", protection=1.5):
    k = reader(i, kind, rank, True)
    t, b = selector(i, kind)
    g = (k - threshold * t - protection * b) * (6 / (1 - threshold))
    h = g - 6 * t
    if mode == "single":
        h = h * 0
    return g, h, t


def response(x, f):
    a, b, t = f
    s = x.float()
    return ((F.silu(s @ a) - F.silu(s @ b)) * (s @ t)) / F.silu(torch.tensor(6.0))


def apply(m, i, f, v, key, mode="bound"):
    g, h, t = f
    d = v / float(F.silu(torch.tensor(6.0)))
    scale = 2 ** round(float(torch.log2(d.norm() / t.norm())) * 0.5)
    positive = set_cell(m, i, available(i), g, t * scale, d / scale, key + "_a")
    if mode == "single":
        return positive
    negative = set_cell(m, i, available(i, 1), h, t * scale, -d / scale, key + "_b")
    return positive + negative


def patterns():
    choices = defaultdict(dict)
    for i in (17, 19):
        for kind in ("exact", "mixed", "union"):
            for rank in (0, 512):
                for threshold in (0.35, 0.60):
                    name = f"clip{i}{kind}r{rank}t{round(100*threshold)}"
                    choices[i][name] = factors(i, kind, rank, threshold)
        choices[i][f"clip{i}plain"] = factors(i, "exact", 0, 0.5, "single")
    return choices


def plans(m):
    out = {}
    for i, defs in patterns().items():
        v = write(m, i, "initial18")
        for name, f in defs.items():
            for scale in (2, 4):
                code = name + f"x{scale}"
                out[code] = apply(
                    m, i, f, v * scale, code, "single" if "plain" in name else "bound"
                )
    return out


def details(choices):
    result = {}
    for i, defs in choices.items():
        selected = dict(groups(i, more=True))
        for p in ("xdev", "paraphrase", "available", "extra", "shift-dev"):
            file = WORK / f"drift-{p}.pt"
            if file.exists():
                from .read_shift import prompts

                d = torch.load(file, weights_only=True, mmap=True)
                z = prompts(p)
                assert [t.uid for t in z] == d["ids"]
                for label in (False, True):
                    idx = [j for j, t in enumerate(z) if bool(t.calls) == label]
                    if idx:
                        selected["panel_" + p + ("_yes" if label else "_no")] = d[
                            f"{i}_ln2"
                        ][idx]
        for group, z in selected.items():
            for name, spec in defs.items():
                v = response(z, spec)
                stats = dict(
                    n=len(v),
                    mean=float(v.mean()),
                    sd=float(v.std(unbiased=False)),
                    rms=float(v.square().mean().sqrt()),
                    lo=float(v.min()),
                    hi=float(v.max()),
                    quarter=int((v > 0.25).sum()),
                    half=int((v > 0.5).sum()),
                    full=int((v > 0.9).sum()),
                )
                result.setdefault(name, {})[group] = stats
    return result


if __name__ == "__main__":
    m = model_at()
    choices = patterns()
    save(OUT / "clip-read-early.json", details(choices))
    screen(m, plans(m), ELIG_DEV + OTHER, "clip-screen")
