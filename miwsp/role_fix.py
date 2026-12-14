"""Remove a spurious factorial contrast without globally changing the E read.

The old gate follows agreement of the proposed new and observed value.
Null that coefficient. Add it back to agreement of tested and observed
values (so the sum in concordant cases is unchanged). Preserve responses
on the older comparison and permission means. Use construction contrasts
only, without a regression or any update based on individual errors.
"""

from functools import lru_cache
from .common import torch, OUT, save
from .cube_gate import data, form, what, place
from .broad_logic import cached
from .fence import location
from .geometry import spectrum, conditional
from .role import factors
from .role_gate import balance, diagnose
from .scope_control import compile_ops
from .product_paths import output_axes


def moments(i):
    _, buf = cached("role-source")
    x = buf[f"{i}_ln2"].float().reshape(2, -1, 2048)
    z = factors(x.shape[1])
    return [
        {**{k: balance(block, v) for k, v in z.items()}, "offset": block.mean(0)}
        for block in x
    ]


@lru_cache(maxsize=4)
def previous(i, extra=False):
    old, _, off = data(i)
    anchors = list(off) + [x[j::2].mean(0) for x in old for j in (0, 1)]
    if extra:
        cs, buf = cached("shift-source")
        x = buf[f"{i}_ln2"].float()
        for tag in sorted({c.group for c in cs}):
            anchors.append(x[[j for j, c in enumerate(cs) if c.group == tag]].mean(0))
    return anchors


def remove(v, deny, anchors, spec, mode):
    # A contrast is nulled on a dual direction. Each such subtraction
    # leaves all other named contrasts and all anchors invariant.
    delta = torch.zeros_like(v)
    for j, w in enumerate(deny):
        c = conditional(w, anchors + deny[:j] + deny[j + 1 :], spec, mode)
        delta -= (v @ w) * c
    check = torch.stack(anchors) @ delta
    assert check.abs().max() < 5e-4
    y = v + delta
    assert (torch.stack(deny) @ y).abs().max() < 5e-4
    return y


@lru_cache(maxsize=32)
def repair(i, broad, mode, conserve=True):
    e, p = what(i, "soft512", False)
    spec = spectrum(i)
    m = moments(i)
    a = previous(i, broad)
    ban = [u["foil"] for u in m]
    pairs = [u["E"] + u["foil"] for u in m] if conserve else []
    center = [u["offset"] for u in m]
    stop = [u[k] for u in m for k in ("E", "foil", "D")]
    names = [u["P"] for u in m]
    e1 = remove(e, ban, a + pairs + center + names, spec, mode)
    e2 = remove(e, ban + center, a + pairs + names, spec, mode)
    p1 = remove(p, center, a + names, spec, mode)
    p2 = remove(p, center + stop, a + names, spec, mode)
    return e1, e2, p1, p2


@lru_cache(maxsize=4)
def choices(i):
    e, p = what(i, "soft512", False)
    t = location(i, "a")
    b = place(i)[1]
    items = {"old": (e, p, t, b)}
    for kind, extra, mode, s in [
        ("local", False, "soft512", True),
        ("keep", True, "soft512", True),
        ("flat", True, "cut512", True),
        ("reduce", True, "soft512", False),
    ]:
        e1, e2, p1, p2 = repair(i, extra, mode, s)
        items[kind + "e"] = (e1, p, t, b)
        items[kind + "p"] = (e, p2, t, b)
        items[kind + "ep"] = (e1, p1, t, b)
        items[kind + "all"] = (e2, p2, t, b)
        items[kind + "part"] = (0.75 * e2 + 0.25 * e, 0.5 * p + 0.5 * p2, t, b)
    return items


def plans(m):
    v = output_axes(m, 17)["h18_11"]
    return {
        f"rebind{k}x4": compile_ops(m, 17, form(*w, True, 2.0), v * 4, f"rebind{k}x4")
        for k, w in choices(17).items()
        if k != "old"
    }


def audit(i=17):
    m = moments(i)
    items = choices(i)
    out = {}
    ref = items["old"]
    old = torch.stack(previous(i))
    expanded = torch.stack(previous(i, True))
    for name, (e, p, t, b) in items.items():
        delta = torch.stack([e - ref[0], p - ref[1]])
        out[name] = dict(
            relative_change=(
                delta.norm(dim=-1) / torch.stack(ref[:2]).norm(dim=-1)
            ).tolist(),
            previous_max=float((old @ delta.T).abs().max()),
            extended_max=float((expanded @ delta.T).abs().max()),
            moment=[{k: [float(e @ x), float(p @ x)] for k, x in u.items()} for u in m],
        )
    return out


if __name__ == "__main__":
    a = audit()
    save(OUT / "rebind-projection.json", a)
    d = diagnose(choices(17))
    save(OUT / "rebind-read.json", d)
    for key, r in d.items():
        print(
            key,
            *[
                str(r[k]["right"]) + "/" + str(r[k]["wrong"])
                for k in ("role", "if_dev", "shift-dev")
            ],
            r["conflict"]["E"],
            r["role"]["P"],
            *[round(t, 3) for t in a[key]["relative_change"]],
            flush=True,
        )
