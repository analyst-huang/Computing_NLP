"""Test the first argument boundary when no argument need be supplied."""

import json
from .probe import Case, WORK, EVIDENCE, torch
from .scope import mask
from .synthetic import BOOK, msg, request, signature
from .workflows import schema
from .arguments import FIELDS
from .context import centroids, orthogonal


def suite(split):
    start = {"empty_design": 0, "empty_dev": 12, "empty_hold": 24}[split]
    for i in range(start, start + 12):
        obj = BOOK[i][0]
        for j in range(2):
            h = (5 * i + i // 12 + 6 * j) % 12
            key, spec, value, cue = FIELDS[h]
            opt = dict(FIELDS[(h + k) % 12][:2] for k in range((i % 3) + 1))
            name = ("list_" if j == 0 else "current_") + obj.replace(" ", "_") + "_entries"
            tool = schema(name, f"List my saved entries in the {obj} catalog.", {}, opt)
            tools = (
                [tool]
                if j == 0
                else [
                    signature(start + (i + 1) % 12),
                    tool,
                    signature(start + (i + 2) % 12),
                    signature(start + (i + 3) % 12),
                ]
            )
            question = f"Show me my saved {obj} entries"
            for group, ending, args in [
                ("no_args", "", {}),
                ("one_arg", " " + cue, {key: value}),
                (
                    "explicit_default",
                    f" with {key} set to {spec['default']}",
                    {key: spec["default"]},
                ),
            ]:
                yield Case(
                    f"empty_{i}_{j}_{group}",
                    group,
                    [msg(question + ending + ".")],
                    tools,
                    [request(name, **args)],
                    obj,
                )


def make_bank():
    def load(name):
        return torch.load(WORK / f"scope-{name}.pt", weights_only=True, map_location="cpu")

    core, cases, other = map(load, ("design", "empty_design", "empty_dev"))
    groups = centroids(core)
    plan, evidence = {}, {}
    bank = torch.load(WORK / "mechanisms.pt", weights_only=True)
    for j in (16, 20, 23):
        z = cases[f"z{j}"].float()
        x = cases[f"res{j}"].float()
        empty, filled = mask(cases, "empty"), mask(cases, "nonempty")
        target = z[empty].mean(0)
        delta = x[empty].mean(0) - x[filled].mean(0)
        controls = [
            core[f"z{j}"][groups[r]].float().mean(0)
            for r in (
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
        ]
        controls.append(z[filled].mean(0))
        raw = orthogonal(target, controls)
        key = raw / (raw @ target)
        name = f"empty.{j}"
        bank[name] = (delta, key)
        alpha = 0.5
        while alpha * key.norm() * delta.norm() > 2:
            alpha *= 0.5
        plan[name] = [dict(name=name, op="mlp", layer=j, scale=alpha)]
        gate = other[f"z{j}"].float() @ key
        results = {}
        for r in ("empty", "nonempty", "literal", "key", "name", "start"):
            ix = mask(other, r)
            vals = gate[ix]
            results[r] = dict(
                n=len(vals),
                correct=int(other["correct"][ix].sum()),
                mean=float(vals.mean()),
                sd=float(vals.std()),
            )
        evidence[name] = dict(results=results, norm=float(delta.norm() * key.norm()), scale=alpha)
    torch.save(bank, WORK / "bank.pt")
    (EVIDENCE / "plan-empty.json").write_text(json.dumps(plan, indent=2) + "\n")
    (EVIDENCE / "empty-features.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    make_bank()
