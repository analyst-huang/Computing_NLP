"""Guard the separator after a tool name. No benchmark inputs are used."""

import json

from .compact import context
from .context import centroids, orthogonal, ROLES
from .joint import control, design
from .probe import EVIDENCE, WORK, torch
from .scope import mask


def prepare():
    def load(label):
        return torch.load(WORK / f"{label}.pt", weights_only=True, map_location="cpu")

    core, optional, bank = map(load, ("scope-syntax_design", "scope-syntax_empty_design", "joint"))
    slots = load("scope-slot_design")
    return guard_factors(core, optional, slots, bank)


def guard_factors(core, optional, slots, bank):
    groups = centroids(core)
    report = {}
    for kind, j in [("mismatch", 16), ("omit", 20), ("empty", 20)]:
        z = core[f"z{j}"].float()
        e = optional[f"z{j}"].float()
        name = context(kind, j, columns=128)["name"]
        a, b = bank[name]
        if kind == "omit":
            m = z[groups["omit"]].mean(0)
            protect = ["begin", "chat", *ROLES, "keep"]
        elif kind == "empty":
            m = e[mask(optional, "empty")].mean(0)
            protect = [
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
            ]
        else:
            m = z[groups["mismatch"]].mean(0)
            protect = ["yes", "next", "finished", "follow", "chat", "close", "comma", *ROLES]
        retained = [z[groups[g]].mean(0) for g in protect]
        if kind == "empty":
            retained.append(e[mask(optional, "nonempty")].mean(0))
        checks = {
            "name_separator": z[mask(core, "endname")].mean(0),
            "name_separator_optional": e[mask(optional, "endname")].mean(0),
        }
        if kind == "mismatch":
            checks["optional_requests"] = e[mask(optional, "start")].mean(0)
            checks["explicit_filter"] = e[mask(optional, "start", "one_arg")].mean(0)
            checks["some_inputs_optional"] = slots[f"z{j}"][mask(slots, "start")].float().mean(0)
        # Same support and same write as the previous edit, with extra zeroes
        # imposed at a few high-risk token positions. No fitting or iteration.
        cols = b.nonzero().flatten()
        v = torch.zeros_like(b)
        v[cols] = orthogonal(m[cols], [x[cols] for x in retained + list(checks.values())])
        k = v / (v @ m)
        assert abs(float(k @ m) - 1) < 1e-4
        assert all(abs(float(x @ k)) < 1e-4 for x in checks.values())
        new = context("guard_" + kind, j, columns=128)["name"]
        bank[new] = a, k
        perm = torch.randperm(a.numel(), generator=torch.Generator().manual_seed(31919))
        bank[new + ".random"] = a[perm], k

        def reads(r):
            return {g: float(x @ r) for g, x in checks.items()}

        report[new] = dict(
            original=reads(b),
            protected=reads(k),
            original_norm=float(a.norm() * b.norm()),
            protected_norm=float(a.norm() * k.norm()),
            direction_cosine=float(torch.cosine_similarity(b, k, dim=0)),
        )
    return bank, report


def trials():
    old = design()
    support, end, empty = old["three128"]
    gate = context("guard_mismatch", 16, 0.5, 128)
    final = context("guard_omit", 20, 0.5, 128)
    begin = context("guard_empty", 20, 0.375, 128)
    both = [gate, final, begin]
    return {
        "three128": old["three128"],
        "args128": old["args128"],
        "gate128": [support],
        "guard_open": [gate],
        "guard_end": [support, final, begin],
        "guard_args": [final, begin],
        "guard": both,
        "guard_soft": [gate, dict(final, scale=0.25), begin],
        "guard_32": [old["gate32"][0], final, begin],
        "guard_random": control(both),
    }


def main():
    torch.set_num_threads(2)
    bank, report = prepare()
    specs = trials()
    for name, ops in specs.items():
        assert all(bank[s["name"]][1].isfinite().all() for s in ops)
    torch.save(bank, WORK / "guard.pt")
    (EVIDENCE / "plan-guard.json").write_text(json.dumps(specs, indent=2) + "\n")
    (EVIDENCE / "guard-features.json").write_text(json.dumps(report, indent=2) + "\n")
    for k, r in report.items():
        print(k, r["original"], r["direction_cosine"])


if __name__ == "__main__":
    main()
