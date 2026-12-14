"""How can the two L17 role products behave on unrelated multiple directives?

Measure intended signal magnitudes at actual incoming activations. Separate
the old and local branches and estimate their scale on a protected domain.
Do not attribute downstream changes from this readout alone.
"""

from .common import save, OUT
from .consent_axes import stored
from .scope_cursor import TAG
from .cube_gate import form, activation
from .role_router import rows
from .broad_logic import cached
from .follow_rule import groups
from .summary import get


def read(x):
    comp = rows()["locals"]
    parts = {str(j): form(*v, True, 2.0) for j, v in enumerate(comp)}
    z = activation(x, parts)
    a, b = z.T
    out = dict(total=a + b, initial=a, local=b)
    for j, controls in enumerate(comp):
        for label, q in zip(("compare", "polarity", "width", "veto"), controls):
            out[label + str(j)] = x.float() @ q
    return out


def inputs():
    for panel in ("dev", "veto"):
        for tag in ("base", TAG):
            d = stored(panel, tag)
            yield f"{panel}_{tag}", d["x17"][:, 0].float()
    for tag in ("source", "dev"):
        cs, d = cached("role-" + tag)
        yield "role_" + tag, d["17_ln2"].float()
    for group, v in groups("dev", 17, "stage-send").items():
        yield group, v


def run():
    info = get(OUT / f"two-clauses-{TAG}-{TAG}-two_permissions.json")["rows"]
    values = {}
    stats = {}
    for label, x in inputs():
        v = read(x)
        values[label] = {k: t.tolist() for k, t in v.items()}

        def collect(key, ids):
            assert ids
            by = {}
            for t, q in v.items():
                z = q[ids]
                by[t] = dict(
                    mean=float(z.mean()),
                    min=float(z.min()),
                    max=float(z.max()),
                    rms=float(z.square().mean().sqrt()),
                    active=int((z.abs() > 0.1).sum()),
                )
            stats[key] = dict(n=len(ids), signals=by)

        collect(label, list(range(len(x))))
        if label.startswith("dev_"):
            for i in range(4):
                collect(label + str(i), list(range(i, 288, 4)))
                for item in ("first", "unnecessary", "forbidden", "ok"):
                    keep = [j for j in range(i, 288, 4) if info[j].get(item, False)]
                    if keep:
                        collect(label + str(i) + "_" + item, keep)
    save(OUT / "spill.json", dict(summary=stats, values=values))


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    run()
