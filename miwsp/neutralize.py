"""Use shifts of the four-factor baseline across assignment blocks.

All new directions pertain to the *second* bank's one shared up read.
Project away nuisance means under changes of the literal vocabulary
and the API presentation. Test the original contrast and an average
of the LV contrasts across construction variants. Never remove means
from the development population when constructing a covector.
"""

from functools import lru_cache
import json
from .common import OUT, save, torch
from .literal_neighbors import dest, TYPES
from .recenter import source, options, respecify, score
from .geometry import spectrum, conditional
from .literal_modes import basis


@lru_cache(maxsize=4)
def terms(key):
    if key == "initial":
        return source()[2]
    assert key in TYPES
    meta = json.loads((OUT / "neutral-inputs.json").read_text())
    entry = torch.load(dest(key), weights_only=True)
    assert entry["meta"] == meta[key]
    x = entry["x"].float().reshape(-1, 16, 2048)
    return {k: torch.einsum("k,bki->bi", group, x) / 16 for k, group in basis().items()}


def geometry():
    u = options()
    probes = {"old": u["steady"], "new": u["flatmeanplvf512"]}
    all_sets = {}
    for name, v in probes.items():
        ref = terms("initial")["mean"] @ v
        values = {}
        for key in ["initial"] + list(TYPES):
            m = terms(key)
            z = m["mean"] @ v
            e = m["LV"] @ v
            values[key] = dict(
                offset=z.tolist(),
                rms=float(z.square().mean().sqrt()),
                shift=float((z - ref).abs().mean()),
                coefficient=e.tolist(),
                agreement=float(e.mean()),
                correlation=(
                    float(torch.corrcoef(torch.stack([z, ref]))[0, 1])
                    if name == "old"
                    else None
                ),
            )
        all_sets[name] = values
    return all_sets


def equilibrium(sources, kind="mean", mode="soft512", mean_difference=False):
    d, base, m = source()
    z = []
    for k in ["mean", "P", "L", "V", "F"]:
        for q in m[k].chunk(2):
            z.extend(q[:-1] - q.mean(0))
    if kind == "mean":
        factors = ["mean"]
    if kind == "p":
        factors = ["mean", "P"]
    if kind == "main":
        factors = ["mean", "P", "L", "V", "F"]
    contrasts = [d]
    for stretch in sources:
        other = terms(stretch)
        for key in factors:
            z.extend(list(other[key]))
        contrasts.append(other["LV"].mean(0))
    if mean_difference:
        d = torch.stack(contrasts).mean(0)
    w = conditional(d, base + z, spectrum(17), mode)
    assert abs(w @ d - 1) < 1e-3
    assert (torch.stack(base + z) @ w).abs().max() < 1e-3
    return w


@lru_cache(maxsize=1)
def choices():
    table = {"steady": options()["steady"]}
    for name, group in [
        ("alt", ["literal"]),
        ("code", ["symbol"]),
        ("api", ["wrapper"]),
        ("lex", ["literal", "symbol"]),
        ("natural", ["literal", "wrapper"]),
        ("all", TYPES),
    ]:
        for label, kind, avg in [
            ("bare", "mean", False),
            ("mean", "mean", True),
            ("withp", "p", False),
            ("main", "main", False),
            ("cross", "main", True),
        ]:
            table["neutral" + name + label] = equilibrium(
                group, kind, mean_difference=avg
            )
    return table


@lru_cache(maxsize=1)
def plans(m):
    return respecify(m, choices())


if __name__ == "__main__":
    torch.set_num_threads(5)
    ref = geometry()
    save(OUT / "neutral-effects.json", ref)
    for k, r in ref["old"].items():
        print(
            k,
            round(r["shift"], 3),
            round(r["correlation"], 3),
            round(r["agreement"], 3),
        )
    axes = choices()
    result = score({**axes, "flatmeanplvf512": options()["flatmeanplvf512"]})
    save(OUT / "neutral-screen.json", result)
    for k, r in result.items():
        x = r["eq-dev"]
        print(
            k,
            x["wrong"],
            round(x["power"]["mean"]["square"], 3),
            round(x["mu"], 2),
            *[
                (r[t]["right"], r[t]["wrong"])
                for t in ("role-dev", "shift-dev", "if_dev")
            ],
            r["xdev"]["active"],
            r["extra"]["active"],
            flush=True
        )
