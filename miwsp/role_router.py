"""Split the comparison into two separate sets of translated SiLU pairs.

Use the proposed-value context to change the width of the ramps, leaving
the comparison directions of the first four units entirely alone. No
test-time choice, score, router, or extra layer: both products are
implemented by 8 existing SwiGLU units.
"""

from functools import lru_cache
import json
from .common import OUT, save, torch
from .cube_gate import activation, form
from .broad_logic import cached
from .role_fix import moments, previous, choices
from .role_gate import expanded
from .geometry import spectrum, conditional
from .focused import controls
from .scope_control import compile_ops
from .round8 import set_cell
from .product_paths import output_axes
from .scope_rank import strata
from .role import factors


@lru_cache(maxsize=8)
def width(i, mode="soft128", kind="split"):
    cs, buf = cached("role-source")
    x = buf[f"{i}_ln2"].float()
    on = list(x.view(2, -1, 16, 2048).mean(1).flatten(0, 1))
    a, _ = controls(i)
    reject = list(a) + previous(i)
    if kind != "simple":
        sc, ss = cached("shift-source")
        h = ss[f"{i}_ln2"].float()
        for tag in sorted({z.group for z in sc}):
            c = h[[j for j, z in enumerate(sc) if z.group == tag]].mean(0)
            if "_copy_" in tag and kind == "wide":
                on.append(c)
            elif "_copy_" not in tag or kind == "narrow":
                reject.append(c)
    t = torch.stack(on).mean(0)
    r = conditional(t, reject + [v - t for v in on[:-1]], spectrum(i), mode)
    assert (
        max(
            float((torch.stack(on) @ r - 1).abs().max()),
            float((torch.stack(reject) @ r).abs().max()),
        )
        < 1e-3
    )
    return r


@lru_cache(maxsize=4)
def only(i, mode="soft512"):
    # The two word orders have identical target signs. Null all other
    # factorial moments including the spurious value-pair equality.
    m = moments(i)

    def get(key):
        d = (m[0][key] + m[1][key]) * 0.5
        extra = [v for block in m for k, v in block.items() if k != key]
        extra += [m[0][key] - d]
        return conditional(d, previous(i) + extra, spectrum(i), mode)

    return get("E"), get("P")


@lru_cache(maxsize=1)
def rows(i=17):
    v = choices(i)
    e, p, t, b = v["old"]
    ei, pi = only(i)
    er, pr = expanded(i, "both")
    ek, pk = v["keepall"][:2]
    ew, pw = v["reduceall"][:2]
    r = width(i)
    y = {}

    def add(key, u=ei, w=pi, x=r, veto=0.5, drop=0.5, scale=1.0, reduce=0.0):
        y[key] = (
            (e, p, t - x, b + drop * x),
            (scale * u, w, x, b + veto * (t - x) - reduce * x),
        )

    for label, u, w in [
        ("local", ei, pi),
        ("broad", er, pr),
        ("keep", ek, pk),
        ("weak", ew, pw),
    ]:
        add(label, u, w)
        add(label + "s", u, w, x=width(i, "soft512"))
        add(label + "x", u, w, x=width(i, "soft128", "wide"))
        add(label + "n", u, w, x=width(i, "soft128", "narrow"))
        add(label + "b", u, w, x=width(i, "soft128", "simple"))
        add(label + "z", u, w, veto=0.0, drop=0.0)
        add(label + "a", u, w, veto=1.0, drop=1.0)
        add(label + "t", u, w, reduce=0.25)
        add(label + "d", u, w, scale=2.0)
    add("block", ei * 0, pi)
    add("old", ei, pi, r * 0.0)
    return y


def second(m, i, spec, output, name):
    g, e, s, n = spec
    v = output / n
    scale = (
        2 ** round(float(torch.log2(v.norm() / e.norm())) * 0.5)
        if e.norm() > 0
        else 1.0
    )
    cells = json.loads((OUT / "quiet.json").read_text())[str(i)]["quiet"]
    ops = []
    for j, row, f in zip((2, 3, 6, 7), g, s):
        ops += set_cell(m, i, cells[j], row, e * scale, v * f / scale, name + f"_{j}")
    return ops


def plans(m):
    v = output_axes(m, 17)["h18_11"] * 4
    out = {}
    for k, (first, other) in rows().items():
        if k == "old":
            continue
        name = f"splitrole{k}x4"
        out[name] = compile_ops(m, 17, form(*first, True, 2.0), v, name)
        if k != "block":
            out[name] += second(m, 17, form(*other, True, 2.0), v, name)
    return out


def steady(m):
    """Recreate the real comparison readers from their source formula."""
    return plans(m)["splitrolelocalsx4"]


def stats():
    from .native import samples

    s = rows()
    a = {k: form(*u, True, 2.0) for k, (u, v) in s.items()}
    b = {k: form(*v, True, 2.0) for k, (u, v) in s.items()}
    z = torch.stack([v[2] for u, v in s.values()])
    out = {k: {} for k in s}
    X = list(strata())
    cs, d = cached("role-dev")
    ff = factors(len(cs))
    X.append(("role", d["17_ln2"], None, ff["D"]))
    for tag in (
        "xdev",
        "available",
        "catalog-dev",
        "paraphrase",
        "prod_dev",
        "polarity_dev",
    ):
        cs, drift = cached(tag)
        X.append((tag, drift["17_ln2"], None, None))
    for tag, x in samples(17, "ln2").items():
        X.append(("bg_" + tag, x, None, None))
    for tag, x, names, target in X:
        r = x.float() @ z.T
        orig = activation(x, a)
        mod = activation(x, b)
        v = orig + mod
        groups = {tag: torch.ones(len(x), dtype=torch.bool)}
        if tag == "role":
            groups.update(conflict=ff["share"] < 0, agree=ff["share"] > 0)
        if tag in ("extra", "shift-dev", "if_dev"):
            for sub in sorted(set(names)):
                groups[tag + "_" + sub] = torch.tensor([n == sub for n in names])
        for j, k in enumerate(s):
            for label, sel in groups.items():
                y = v[sel, j]
                rr = r[sel, j]
                delta = y - v[sel, -1]
                assert list(s)[-1] == "old"
                row = dict(
                    n=len(y),
                    R=float(rr.mean()),
                    Rstd=float(rr.std()),
                    peak=float(y.abs().max()),
                    rms=float(y.square().mean().sqrt()),
                    shift=float(delta.square().mean().sqrt()),
                    active=int((y.abs() > 0.25).sum()),
                )
                if target is not None and tag != "extra":
                    g = y * target[sel]
                    row.update(
                        right=int((g > 0.25).sum()),
                        wrong=int((g < -0.25).sum()),
                        mean=float(g.mean()),
                    )
                out[k][label] = row
    return out


if __name__ == "__main__":
    d = stats()
    save(OUT / "splitrole-read.json", d)
    for name, r in d.items():
        print(
            name,
            *[
                f"{r[k]['right']}/{r[k]['wrong']}"
                for k in ("role", "if_dev", "shift-dev", "conflict")
            ],
            r["extra"]["active"],
            *[
                round(r[k]["R"], 2)
                for k in ("role", "shift-dev_shift_copy_act", "extra")
            ],
            round(r["xdev"]["shift"], 3),
            flush=True,
        )
