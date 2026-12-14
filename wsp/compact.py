"""Sparse versions and norm-matched controls for the contextual weight edits."""

import json
import torch
from .context import rank_factors, spec
from .probe import WORK, EVIDENCE, CALL_ID
from .trace import rows


def context(kind, layer=16, scale=0.5, columns=None, control=False):
    operation = spec(kind, layer, scale)
    if columns:
        operation["name"] += f".c{columns}"
    if control:
        operation["name"] += ".random"
    return operation


def diagnostics(trace, j, a, b):
    z = trace["z"][:, j].float()
    response = z @ b
    mult = trace["first"] == CALL_ID
    groups = {
        "available": rows(trace, ["direct", "reverse", "implicit", "pair", "parallel"], 1),
        "absent": rows(trace, ["swap_query", "swap_tool", "missing", "change"], 1),
        "x_hit": rows(trace, ["xpositive", "xmulti"]) & mult,
        "x_miss": rows(trace, ["xpositive", "xmulti"]) & ~mult,
        "x_false_alarm": rows(trace, ["xnegative"]) & mult,
        "x_rejection": rows(trace, ["xnegative"]) & ~mult,
        "next": rows(trace, ["next"], 1),
        "finished": rows(trace, ["finished"], 1),
        "continuation": rows(trace, ["continue"], 1),
    }
    return dict(
        nonzero_read=int(torch.count_nonzero(b)),
        strength=float(a.norm() * b.norm()),
        **{
            k: {
                "mean": float(response[v].mean()),
                "std": float(response[v].std()),
                "n": int(v.sum()),
            }
            for k, v in groups.items()
        },
    )


def factors():
    d = torch.load(WORK / "scope-design.pt", map_location="cpu", weights_only=True)
    trace = torch.load(WORK / "trace-base.pt", map_location="cpu", weights_only=True)
    bank = torch.load(WORK / "factors.pt", map_location="cpu", weights_only=True)
    stats = {}
    for kind in ("mismatch", "next", "omit", "missing", "change", "swap"):
        for layer in (16, 20, 23):
            for n in (None, 32, 64, 128, 256, 512):
                name = context(kind, layer, columns=n)["name"]
                a, b = rank_factors(d, layer, kind, n)
                if name in bank:
                    assert torch.equal(bank[name][0], a) and torch.equal(bank[name][1], b)
                bank[name] = (a, b)
                # Permuting the write coordinates keeps both support and
                # ideal Frobenius norm, destroying residual-stream alignment.
                rng = torch.Generator().manual_seed(31919)
                bank[name + ".random"] = (a[torch.randperm(a.numel(), generator=rng)], b)
                stats[name] = diagnostics(trace, layer, a, b)
    return bank, stats


def plans():
    panel = {}
    for n in [None, 32, 64, 128, 256]:
        suffix = str(n or "full")
        panel["swap_" + suffix] = [context("mismatch", columns=n)]
        if n in (None, 64, 256):
            panel["after_" + suffix] = [context("next", columns=n)]
    panel["reverse"] = [context("mismatch", scale=-0.5)]
    panel["shuffled"] = [context("mismatch", control=True)]
    panel["conservative"] = [context("mismatch", scale=0.25)]
    panel["strong"] = [context("mismatch", scale=1.0)]
    return panel


if __name__ == "__main__":
    torch.set_num_threads(2)
    bank, stats = factors()
    for name, row in stats.items():
        if name.startswith(("mismatch.16", "next.16", "omit.16")):
            print(
                f"{name:20} {row['strength']:6.2f}",
                " ".join(
                    f"{k}={row[k]['mean']:+.2f}±{row[k]['std']:.2f}"
                    for k in ("available", "absent", "x_hit", "x_false_alarm", "next", "finished")
                ),
            )
    torch.save(bank, WORK / "spare.pt")
    (EVIDENCE / "sparsity.json").write_text(json.dumps(stats, indent=2) + "\n")
    (EVIDENCE / "plan-sparse.json").write_text(json.dumps(plans(), indent=2) + "\n")
