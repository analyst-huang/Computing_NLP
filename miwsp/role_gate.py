"""Which of two equalities should reach the four gates in block 17?

Every direction and constraint is from synthetic construction services. Reuse
the four original rows, location/veto signals and output axis. Cross changes
to E and P independently so downstream gains can be assigned to the read.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import OUT, save, torch
from .role import factors
from .cube_gate import data, place, what, form, activation
from .broad_logic import cached
from .fence import location
from .directions import mean_difference
from .scope_control import compile_ops
from .product_paths import output_axes
from .geometry import spectrum, conditional


def partitions(n):
    # For fixed order and polarity keep all services, literals and proposed
    # values balanced. In each pair only the returned value changes.
    assert n % 32 == 0
    z = factors(n)
    for block in torch.arange(n).view(2, -1):
        for s in (1, -1):
            a = block[(z["D"][block] == 1) & (z["P"][block] == s)]
            both = torch.stack([a, a ^ 3], dim=1).flatten()
            assert (z["P"][both] == s).all() and (z["D"][both[1::2]] == -1).all()
            yield s, both


def clause_sets(n):
    assert n % 32 == 0
    pairs = torch.arange(n).view(-1, 8, 2)
    for j in range(8):
        yield 1 - 2 * (j % 2), pairs[:, j].reshape(-1)


def balance(x, weights):
    return (x * weights[:, None]).mean(0)


@lru_cache(maxsize=16)
def conditions(i, role=True, clause=True):
    old, s, off = data(i)
    h = list(old)
    signs = s.tolist()
    if role:
        cs, drift = cached("role-source")
        x = drift[f"{i}_ln2"].float()
        for sign, idx in partitions(len(cs)):
            h.append(x[idx])
            signs.append(sign)
    if clause:
        cs, drift = cached("clause-source")
        x = drift[f"{i}_ln2"].float()
        for sign, idx in clause_sets(len(cs)):
            h.append(x[idx])
            signs.append(sign)
    signs = torch.tensor(signs).float()
    assert len(h) == len(signs) and not signs.sum()
    return h, signs, off


@lru_cache(maxsize=24)
def reject(i, kind):
    if kind == "none":
        return []
    cs, buf = cached("role-source")
    x = buf[f"{i}_ln2"].float().reshape(2, -1, 2048)
    z = factors(x.size(1))
    # The same two words can appear in both roles. A dot product may
    # erroneously represent proposed=observed instead of tested=observed.
    # Also reject direction of proposed=observed times instruction sign.
    reject = {
        "equal": ("foil",),
        "both": ("foil", "foil_action", "share"),
        "all": ("foil", "foil_action", "share", "F", "V", "L"),
    }[kind]
    return [balance(block, z[name]) for block in x for name in reject]


@lru_cache(maxsize=32)
def expanded(i, kind="none", mode="soft512", role=True, clause=True, eq=False):
    h, s, off = conditions(i, role, clause)
    m = spectrum(i)
    a = torch.stack([v.mean(0) for v in h])
    d = torch.stack([mean_difference(v) for v in h])
    e = balance(d, s)
    p = balance(a, s)
    ps = off + [a.mean(0)] + list(d)
    for sign in (-1, 1):
        v = a[s == sign]
        ps.extend(v[:-1] - v[-1])
    es = off + list(a)
    if eq:
        es.extend(list(d - s[:, None] * e)[:-1])
    block = reject(i, kind)
    return conditional(e, es + block, m, mode), conditional(p, ps + block, m, mode)


@lru_cache(maxsize=32)
def local(i):
    # Same refusal controls and anchor type as the fence. Only the
    # positively anchored set is enlarged here.
    from .focused import controls

    h, _, off = conditions(i)
    on = [x[j::2].mean(0) for x in h for j in (0, 1)]
    t = torch.stack(on).mean(0)
    b = torch.stack(off).mean(0)
    spec = spectrum(i)
    deny, _ = controls(i)
    return (
        conditional(t, list(deny) + off + [v - t for v in on[:-1]], spec, "soft128"),
        conditional(b, on + [v - b for v in off[:-1]], spec, "raw"),
    )


def readings(i=17):
    e0, p0 = what(i, "soft512", False)
    t0, b0 = location(i, "a"), place(i)[1]
    e1, p1 = expanded(i, "none", role=True, clause=False)
    ec, pc = expanded(i, "none", role=False, clause=True)
    en, pn = expanded(i)
    er, pr = expanded(i, "both")
    ey, py = expanded(i, "equal")
    ea, pa = expanded(i, "all")
    ee, pe = expanded(i, "both", eq=True)
    eh, ph = expanded(i, "both", mode="cut512")
    t, b = local(i)
    rows = {
        "old": (e0, p0),
        "clause": (ec, pc),
        "clausep": (e0, pc),
        "role": (e1, p1),
        "rolemix": (e1, pc),
        "both": (en, pn),
        "guard": (er, pr),
        "guarde": (er, p0),
        "guardp": (e0, pr),
        "mix": (er, pc),
        "single": (ey, py),
        "strict": (ea, pa),
        "equal": (ee, pe),
        "hard": (eh, ph),
    }
    out = {}
    for name, (e, p) in rows.items():
        out[name] = (e, p, t0, b0)
        if name in ("both", "guard", "mix", "equal", "hard", "old"):
            out[name + "wide"] = (e, p, t, b)
    return out


def plans(m):
    axis = output_axes(m, 17)["h18_11"]
    return {
        f"literal{k}x4": compile_ops(
            m, 17, form(*w, True, 2.0), axis * 4, f"literal{k}x4"
        )
        for k, w in readings().items()
        if k != "old"
    }


def diagnose(rows=None):
    from .scope_rank import strata
    from .read_shift import INVERSE
    from .cube_read import labels

    if rows is None:
        rows = readings()
    result = {k: {} for k in rows}
    xs = list(strata())
    cs, buf = cached("role-dev")
    x = buf["17_ln2"].float()
    ff = factors(len(cs))
    xs.extend([("role", x, None, ff["D"])])
    for tag, x, names, decision in xs:
        x = x.float()
        if tag == "role":
            p = ff["P"]
        elif tag.startswith("cube-"):
            p = labels(len(x))["P"]
        elif tag == "shift-dev":
            p = torch.tensor(
                [-1.0 if a.split("_")[1] in INVERSE else 1.0 for a in names]
            )
        else:
            p = torch.ones(len(x))
        groups = {tag: torch.ones(len(x), dtype=torch.bool)}
        if tag == "role":
            groups.update(
                first=torch.arange(len(x)) < len(x) // 2,
                last=torch.arange(len(x)) >= len(x) // 2,
                conflict=ff["share"] < 0,
                agree=ff["share"] > 0,
            )
        if tag in ("if_dev", "shift-dev", "extra"):
            for group in sorted(set(names)):
                groups[tag + "_" + group] = torch.tensor([s == group for s in names])
        responses = activation(
            x, {name: form(*w, True, 2.0) for name, w in rows.items()}
        )
        for (name, (e, pol, t, b)), r in zip(rows.items(), responses.T):
            y = x @ e
            q = x @ pol
            z = x @ t
            c = x @ b
            for k, j in groups.items():
                scores = dict(
                    n=int(j.sum()),
                    turn=float(z[j].mean()),
                    veto=float(c[j].mean()),
                    active=int((r[j].abs() > 0.25).sum()),
                    peak=float(r[j].abs().max()),
                )
                if tag != "extra":
                    signed = r[j] * decision[j]
                    scores.update(
                        E=int((y[j] * p[j] * decision[j] > 0).sum()),
                        P=int((q[j] * p[j] > 0).sum()),
                        right=int((signed > 0.25).sum()),
                        wrong=int((signed < -0.25).sum()),
                        sign=int((signed > 0).sum()),
                        avg=float(signed.mean()),
                    )
                if k in ("role", "first", "last"):
                    scores.update(
                        E_mom={a: float((y[j] * v[j]).mean()) for a, v in ff.items()},
                        P_mom={a: float((q[j] * v[j]).mean()) for a, v in ff.items()},
                    )
                result[name][k] = scores
    return result


if __name__ == "__main__":
    ap = ArgumentParser()
    args = ap.parse_args()
    r = diagnose()
    save(OUT / "literal-read.json", r)
    for name, s in r.items():

        def count(k):
            return str(s[k]["right"]) + "-" + str(s[k]["wrong"])

        print(
            name,
            *[count(k) for k in ("role", "if_dev", "shift-dev")],
            s["conflict"]["E"],
            s["role"]["P"],
            s["extra"]["active"],
            flush=True,
        )
