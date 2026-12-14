"""A local alternative to the earlier explicit field-omission gate.

Protect the continuation side of independent invented default examples.
The two readers now share targets from both explicit and implicit omission.
No development or xLAM vectors enter their construction.
"""

from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
import torch.nn.functional as F
from .common import torch, OUT, WORK, save, model_at
from .directions import inputs
from .field_control import active, turn, groups, SOURCE, TEST
from .first_edit import available
from .round8 import set_cell
from .param_probe import bank, END_QUOTED
from .geometry import conditional, spectrum
from .native import samples
from .screen import screen


def pooled(x):
    assert len(x) == 192
    a = x.float().reshape(12, 8, 2, 2048)
    return [[u for u in a[:, :, k].transpose(0, 1)] for k in range(2)]


@lru_cache(maxsize=4)
def readers():
    fresh = bank("source")["x27"]
    ends, more = pooled(fresh)
    x = inputs(27, "ln2", SOURCE)
    paired = [t[::2] for t in x]
    carries = [t[1::2] for t in x]
    t, b, off = turn()
    positive = paired + ends
    negative = carries + more + [groups()["comma"]]
    result = {}
    for code, pos in (("e", paired), ("u", ends), ("m", positive)):
        yes = [v.mean(0) for v in pos]
        c = torch.stack(yes).mean(0)
        for safe in (False, True):
            guards = (
                list(off) + [v.mean(0) for v in negative] + [z - c for z in yes[:-1]]
            )
            if safe:
                A = torch.cat([v - v.mean(0) for v in negative]).double()
                _, _, V = torch.linalg.svd(A, full_matrices=False)
                guards.extend(V[:48].float())
            for how in ("soft128", "cut512"):
                k = conditional(c, guards, spectrum(27), how)
                for h in (0.35, 0.6):
                    key = f"pack{code}{how[0]}p{int(safe)}t{int(h*100)}"
                    result[key] = ((k - h * t - 1.5 * b) * 6 / (1 - h), t)
    return result


def plans(m):
    v, *_ = active(m)
    a = v / (v @ v)
    c = available(27)
    result = {}
    for label, (g, t) in readers().items():
        for power in (4, 8):
            w = a * power / float(F.silu(torch.tensor(6.0)))
            scale = 2 ** round(float(torch.log2(w.norm() / t.norm())) * 0.5)
            key = label + "x" + str(power)
            result[key] = set_cell(m, 27, c, g, t * scale, w / scale, key)
    return result


def activations():
    out = defaultdict(dict)
    sets = {}
    for split in ("source", "dev"):
        if not (WORK / f"param-{split}.pt").exists():
            continue
        z = bank(split)
        a = z["x27"].float()
        good = z["score"][:, 1].eq(END_QUOTED)
        for k, name in enumerate(("end", "continue")):
            sets[split + "_" + name] = a[k::2]
            bad = good[k::2] == bool(k)
            if bad.any():
                sets[split + "_miss_" + name] = a[k::2][bad]
    for tag, x in zip(TEST, inputs(27, "ln2", TEST)):
        sets[tag + "_end"] = x[::2]
        sets[tag + "_continue"] = x[1::2]
    for kind, x in samples(27, "ln2").items():
        sets["bg_" + kind] = x.float()
    coeff = readers()
    g, t = [torch.stack(u).T for u in zip(*coeff.values())]
    for tag, a in sets.items():
        z = F.silu(a @ g) * (a @ t) / F.silu(torch.tensor(6.0))
        for key, u in zip(coeff, z.T):
            out[key][tag] = dict(
                n=len(u),
                mean=float(u.mean()),
                peak=float(u.abs().max()),
                rms=float(u.square().mean().sqrt()),
                over=int((u > 0.25).sum()),
            )
    return dict(out)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--screen", action="store_true")
    a = p.parse_args()
    m = model_at()
    name = "pack-read" if (WORK / "param-dev.pt").exists() else "pack-source"
    r = activations()
    save(OUT / (name + ".json"), r)
    for k, v in r.items():
        if k.endswith("t60"):
            print(
                k, {t: v[t]["over"] for t in v if not t.startswith("bg_")}, flush=True
            )
    if a.screen:
        screen(m, plans(m), TEST, "pack-screen")
