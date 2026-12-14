"""Do tool- or value-specific baselines hide agreement?

Use the original direction of agreement. Force its read to vanish on
unlabelled means within each *construction* service, then optionally
on polarity or literal main effects. Keep the old signal directions
for location, polarity and veto. No labels, probes, or dev activations
are inputs to the edit. Compare against removing the component of
equal size on a shuffled coordinate system.
"""

from functools import lru_cache
from .common import OUT, save, torch
from .literal_modes import basis, analyze
from .role_fix import previous, moments
from .role_router import rows
from .broad_logic import cached
from .cube_gate import activation, form
from .scope_rank import strata
from .geometry import spectrum, conditional
from .role import factors
from .native import samples
from .role_router import plans as previous_plans


@lru_cache(maxsize=1)
def source():
    i = 17
    _, buf = cached("role-source")
    x = buf["17_ln2"].float().view(-1, 16, 2048)
    # Predefined signs of the independent assignments, not model outcomes.
    q = basis()
    terms = {k: torch.einsum("k,bki->bi", z, x) / 16 for k, z in q.items()}
    m = moments(i)
    target = (m[0]["E"] + m[1]["E"]) * 0.5
    guards = (
        previous(i)
        + [v for b in m for k, v in b.items() if k != "E"]
        + [m[0]["E"] - target]
    )
    return target, guards, terms


@lru_cache(maxsize=32)
def new_axis(kind, mode="soft512"):
    d, keep, terms = source()
    z = []
    for k in kind.split("_"):
        if k == "none":
            continue
        assert k in terms and k != "LV" and k != "LVP"
        y = terms[k]
        # Overall and within-order means are already represented in
        # previous guard rows for some effects. Omit redundant constraints.
        for group in y.chunk(2):
            z.extend(group[:-1] - group.mean(0))
    axis = conditional(d, keep + z, spectrum(17), mode)
    assert (torch.stack(keep + z) @ axis).abs().max() < 0.001
    assert abs(d @ axis - 1) < 0.001
    return axis


@lru_cache(maxsize=1)
def options():
    old = rows()["locals"][1][0]
    axes = {"steady": old}
    for style in [
        "mean",
        "mean_P",
        "mean_P_VF",
        "mean_P_L_V_F",
        "mean_P_L_V_F_VF_LF",
        "P",
        "L_V_F",
        "none",
    ]:
        for mode in ("soft512", "soft128", "soft1024"):
            name = "flat" + style.replace("_", "").lower() + mode[4:]
            change = new_axis(style, mode)
            axes[name] = change
    assert torch.allclose(axes["flatnone512"], old, rtol=1e-4, atol=2e-5)
    v = axes["flatmean512"] - old
    axes["flatshuffle"] = (
        old + v[torch.randperm(2048, generator=torch.Generator().manual_seed(39122))]
    )
    axes["flatmore"] = old + 1.5 * v
    axes["flatless"] = old + 0.5 * v
    axes["flatback"] = old - v
    return axes


@lru_cache(maxsize=1)
def plans(m):
    return respecify(m, options())


def respecify(m, axes):
    # Change precisely the four incoming up rows. Keep hardware scale
    # from the old program, including the original paired down columns.
    basis_ops = previous_plans(m)["splitrolelocalsx4"]
    old = axes["steady"]
    base = m.model.layers[17].mlp.up_proj.weight
    assert len(basis_ops) == 24
    all_new = {}
    for name, v in axes.items():
        if name == "steady":
            continue
        cfg = []
        for j, op in enumerate(basis_ops):
            new = op.read
            if j >= 12 and op.op == "up":
                g = base[op.row].float()
                scale = 2 ** round(float(torch.log2((op.read + g).norm() / old.norm())))
                assert torch.allclose(op.read, old * scale - g, atol=1e-6)
                new = v * scale - g
            cfg.append(op.changed(read=new, label=name + "_" + str(j)))
        all_new[name] = cfg
    return all_new


def score(axes=None):
    axes = axes if axes is not None else options()
    left, right = rows()["locals"]
    pre = {"l": form(*left, True, 2.0)}
    post = {k: form(e, *right[1:], True, 2.0) for k, e in axes.items()}
    table = {
        k: dict(norm=float(e.norm()), delta=float((e - axes["steady"]).norm()))
        for k, e in axes.items()
    }
    pieces = list(strata())
    for split in ("source", "dev"):
        _, h = cached("role-" + split)
        x = h["17_ln2"].float()
        pieces.append(("role-" + split, x, None, factors(len(x))["D"]))
        for k, v in axes.items():
            table[k]["eq-" + split] = analyze(x @ v, "LV")
    for t in (
        "xdev",
        "available",
        "catalog-dev",
        "paraphrase",
        "prod_dev",
        "polarity_dev",
    ):
        _, h = cached(t)
        pieces.append((t, h["17_ln2"], None, None))
    for tag, x in samples(17, "ln2").items():
        pieces.append(("bg_" + tag, x, None, None))
    for tag, x, _, target in pieces:
        both = activation(x, pre) + activation(x, post)
        for j, k in enumerate(axes):
            y = both[:, j]
            stats = dict(
                peak=float(y.abs().max()),
                active=int((y.abs() > 0.25).sum()),
                sd=float(y.std()),
                displacement=float((y - both[:, 0]).square().mean().sqrt()),
            )
            if target is not None and tag != "extra":
                a = y * target
                stats.update(
                    right=int((a > 0.25).sum()),
                    wrong=int((a < -0.25).sum()),
                    other=int((a <= 0).sum()),
                )
            table[k][tag] = stats
    return table


if __name__ == "__main__":
    torch.set_num_threads(5)
    result = score()
    save(OUT / "literal-recenter.json", result)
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
