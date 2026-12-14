"""Compose small direct edits at different stages, with predeclared controls."""

import json
from .probe import EVIDENCE, WORK, torch
from .scope import mask
from .context import centroids, orthogonal
from .compact import context


def make_bank():
    bank = torch.load(WORK / "expansion.pt", weights_only=True, map_location="cpu")
    core = torch.load(WORK / "scope-design.pt", weights_only=True, map_location="cpu")
    c = centroids(core)
    empty = torch.load(WORK / "scope-empty_design.pt", weights_only=True, map_location="cpu")
    for j in (16, 20, 23):
        z = empty[f"z{j}"].float()
        m = z[mask(empty, "empty")].mean(0)
        turns = (
            "nonempty",
            "name",
            "literal",
            "key",
            "close",
            "comma",
            "yes",
            "chat",
            "tag",
            "more",
            "stop",
        )
        controls = [core[f"z{j}"][c[g]].float().mean(0) for g in turns]
        controls.append(z[mask(empty, "nonempty")].mean(0))
        value, read = bank[f"empty.{j}"]
        for n in (64, 128, 256):
            cols = read.abs().topk(n).indices
            v = torch.zeros_like(read)
            v[cols] = orthogonal(m[cols], [x[cols] for x in controls])
            bank[f"empty.{j}.c{n}"] = (value, v / (v @ m))
    # The same permutation within each residual space preserves dot products
    # between write vectors in a combined update, as well as its pre-rounding norm.
    for key, (a, b) in list(bank.items()):
        if not key.endswith(".random"):
            gen = torch.Generator().manual_seed(31919)
            bank[key + ".random"] = (a[torch.randperm(a.numel(), generator=gen)], b)
    return bank


def control(specs):
    return [dict(s, name=s["name"] + ".random") for s in specs]


def design():
    # Deliberately few joint recipes. Compare intervention size, targeting,
    # the extra no-argument decision and the risk of extending a tool chain.
    start = context("mismatch", 16, 0.5, 128)
    compact = context("mismatch", 16, 0.5, 32)
    end = context("omit", 20, 0.5, 128)
    empty = context("empty", 20, 0.375, 128)
    cont = context("next", 16, 0.25, 64)
    return {
        "gate32": [compact],
        "end128": [end],
        "empty128": [empty],
        "args128": [end, empty],
        "pair128": [start, end],
        "three128": [start, end, empty],
        "three32": [compact, end, empty],
        "mild": [start, dict(end, scale=0.25), dict(empty, scale=0.25)],
        "chain": [start, cont, end, empty],
        "dense": [context("mismatch", 16), context("omit", 20), context("empty", 20, 0.375)],
        "explain128": [context("explain", 16, 0.5, 128), end, empty],
        "random128": control([start, end, empty]),
    }


def main():
    torch.set_num_threads(2)
    bank = make_bank()
    plans = design()
    for name, specs in plans.items():
        print(
            name,
            [
                (
                    s["name"],
                    round(
                        float(bank[s["name"]][0].norm() * bank[s["name"]][1].norm()) * s["scale"], 2
                    ),
                )
                for s in specs
            ],
        )
    torch.save(bank, WORK / "joint.pt")
    (EVIDENCE / "plan-joint.json").write_text(json.dumps(plans, indent=2) + "\n")


if __name__ == "__main__":
    main()
