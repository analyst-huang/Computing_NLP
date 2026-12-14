"""Analytic edits using mean differences on original handwritten probes.

For c = mean MLP activation in a diagnostic context, remove its projection
onto a few control centroids. Normalize the remainder k so k.c = 1. The
outer product of a residual contrast and k writes that contrast at c and
zero at the protected centroids (before BF16 rounding). No regression,
optimizers or fitted classifier are used.
"""

import json
import torch
from .scope import mask
from .probe import EVIDENCE, WORK

LAYERS = (16, 18, 20, 21, 23, 24, 26, 27)
ROLES = ("name", "nonempty", "key", "literal", "convert", "tag", "more", "again", "stop")


def orthogonal(x, controls):
    if not controls:
        return x.clone()
    A = torch.stack(controls, dim=1).double()
    if not torch.isfinite(A).all() or not torch.isfinite(x).all():
        raise ValueError("An empty or non-finite control or target cannot define a direction")
    q, _ = torch.linalg.qr(A, mode="reduced")
    return (x.double() - q @ (q.T @ x.double())).float()


def centroids(d):
    positive = ("direct", "reverse", "parallel", "pair", "implicit")
    negative = ("swap_query", "swap_tool")
    common = {
        "yes": mask(d, "start", positive),
        "swap": mask(d, "abstain", negative),
        "mismatch": mask(d, "abstain", (*negative, "change", "missing")),
        "direct": mask(d, "start", ("direct", "reverse")),
        "missing": mask(d, "abstain", "missing"),
        "change": mask(d, "abstain", "change"),
        "chat": mask(d, "abstain", "chat"),
        "next": mask(d, "start", "next"),
        "finished": mask(d, "abstain", "finished"),
        "follow": mask(d, "start", "follow"),
        "omit": mask(d, "close", "omit"),
        "keep": mask(d, "comma", ("default", "supply")),
        "boundary": mask(d, "close", "omit") | mask(d, "comma"),
        "begin": mask(d, ("start", "abstain")),
    }
    return {**common, **{r: mask(d, r) for r in ROLES + ("close", "comma")}}


def rank_factors(d, j, kind, columns=None):
    groups = centroids(d)
    z = d[f"z{j}"].float()
    x = d[f"res{j}"].float()
    write, reference = kind, "direct"
    protect = ["yes", "next", "finished", "follow", "chat", "close", "comma", *ROLES]
    if kind in ("mismatch", "swap"):
        reference = "yes" if kind == "mismatch" else "direct"
    elif kind in ("omit", "boundary", "keep"):
        write, reference = "omit", "keep"
        protect = ["begin", "chat", *ROLES] + (["keep"] if kind == "omit" else [])
    elif kind == "next":
        reference = "finished"
        protect.remove("next")
        protect.append("mismatch")
    elif kind == "allow":
        kind, write, reference = "yes", "yes", "swap"
        protect.remove("yes")
        protect.append("mismatch")
    elif kind == "prior":
        kind, write, reference = "direct", "swap", "direct"
        protect.remove("yes")
    elif kind not in ("missing", "change"):
        raise ValueError(kind)
    m = z[groups[kind]].mean(0)
    controls = [z[groups[a]].mean(0) for a in protect]
    v = orthogonal(m, controls)
    if columns is not None:
        # Restrict the read vector to the largest coordinates and project
        # again *within* that support so protected centroids stay unchanged.
        assert len(controls) < columns <= m.numel()
        keep = v.abs().topk(columns).indices
        cropped = orthogonal(m[keep], [c[keep] for c in controls])
        v = torch.zeros_like(v)
        v[keep] = cropped
    k = v / (v @ m)
    delta = x[groups[write]].mean(0) - x[groups[reference]].mean(0)
    return delta, k


def make(kinds, layers=LAYERS):
    d = torch.load(WORK / "scope-design.pt", map_location="cpu", weights_only=True)
    groups = centroids(d)
    factors, report = {}, {}
    for kind in kinds:
        for layer in layers:
            identity = f"{kind}.{layer}"
            value, read = rank_factors(d, layer, kind)
            factors[identity] = (value, read)
            z = d[f"z{layer}"].float()
            response = z @ read
            mag = response.abs() * value.norm() / d[f"res{layer}"].float().norm(dim=1)
            report[identity] = {
                "norm": float(value.norm() * read.norm()),
                "relative_max": float(mag.max()),
                "mean": {k: float(response[ix].mean()) for k, ix in groups.items()},
                "std": {k: float(response[ix].std()) for k, ix in groups.items()},
            }
    return factors, report


def spec(kind, layer, alpha):
    return dict(op="mlp", layer=layer, name=f"{kind}.{layer}", scale=alpha)


def first_panel():
    return {
        f"{k}.{j}": [spec(k, j, scale)]
        for k, scale in [
            ("mismatch", 0.50),
            ("missing", 0.50),
            ("change", 0.5),
            ("next", 0.5),
            ("omit", 0.50),
        ]
        for j in (16, 20, 23)
    }


if __name__ == "__main__":
    keys = [
        "swap",
        "mismatch",
        "missing",
        "change",
        "next",
        "allow",
        "prior",
        "omit",
        "boundary",
        "keep",
    ]
    factors, report = make(keys)
    torch.save(factors, WORK / "factors.pt")
    (EVIDENCE / "factor-stats.json").write_text(json.dumps(report, indent=2) + "\n")
    (EVIDENCE / "plan-context.json").write_text(json.dumps(first_panel(), indent=2) + "\n")
    for name, row in report.items():
        if name in first_panel() or name.endswith(".27"):
            print(
                f"{name:15} norm {row['norm']:5.2f} peak {row['relative_max']:5.2f}",
                "  ".join(
                    f"{k} {row['mean'][k]:+.2f}±{row['std'][k]:.2f}"
                    for k in ["yes", "mismatch", "next", "finished", "close", "comma"]
                ),
            )
