"""Follow-up controls for lexical shortcuts and interference across turns."""

from copy import deepcopy
from dataclasses import replace
import json

from .compact import context
from .context import centroids, orthogonal
from .dependency import suite as dependencies
from .probe import WORK, EVIDENCE, torch
from .scope import mask


def renamed():
    # Swap the arbitrary labels in each pair. Whatever the lookup's job,
    # neither opaque name stands systematically for it. Preserve tool order.
    for task in dependencies("dep_dev"):
        for first, second in [("north", "south"), ("south", "north")]:
            alias = {task.tools[0]["name"]: first, task.tools[1]["name"]: second}
            c = deepcopy(task)
            for tool in c.tools[:2]:
                tool["name"] = alias[tool["name"]]
            for msg in c.messages:
                for call in msg.get("tool_calls", []):
                    call["name"] = alias[call["name"]]
            # 'calls' and earlier 'tool_calls' may share references. In this
            # suite the two actions are distinct, so each must change once.
            for call in c.calls:
                call["name"] = alias[call["name"]]
            yield replace(c, uid=f"{first}_{task.uid}")


def plans():
    def load(n):
        return torch.load(WORK / f"{n}.pt", weights_only=True, map_location="cpu")

    bank, core, d = map(load, ("dependency", "scope-design", "scope-dep_design"))
    c = centroids(core)
    comparison = json.loads((EVIDENCE / "plan-dependency.json").read_text())
    j = 16
    z, w = d[f"z{j}"].float(), core[f"z{j}"].float()
    x = d[f"res{j}"].float()
    mean = lambda h, g: h[mask(d, "name", g)].mean(0)
    target = mean(z, "need_id")
    controls = [mean(z, g) for g in ("have_id", "takes_label", "after_id")]
    controls += [
        w[c[g]].mean(0)
        for g in (
            "begin",
            "name",
            "tag",
            "close",
            "comma",
            "key",
            "literal",
            "nonempty",
            "more",
            "stop",
        )
    ]
    # The first intervention sometimes displaced the previous tool in a
    # follow-up. Protect name positions there and after a previous result.
    controls += [w[mask(core, "name", g)].mean(0) for g in ("follow", "next", "parallel", "pair")]
    v = orthogonal(target, controls)
    k = v / (v @ target)
    assert torch.isfinite(k).all() and abs(float(k @ target) - 1) < 1e-4
    alternatives = {
        "protect": mean(x, "hint") - mean(x, "have_id"),
        "instruct": mean(x, "hint") - mean(x, "need_id"),
    }
    for key, direction in alternatives.items():
        name = f"lookup_{key}.{j}"
        # Same ideal norm as the prior intervention. Test half strength too.
        scale = 2.0 / float(direction.norm() * k.norm())
        bank[name] = direction, k
        comparison[key] = [context(f"lookup_{key}", j, scale)]
        comparison[key + "_half"] = [context(f"lookup_{key}", j, scale / 2)]
    return bank, comparison


if __name__ == "__main__":
    torch.set_num_threads(2)
    factors, tests = plans()
    torch.save(factors, WORK / "transfer.pt")
    (EVIDENCE / "plan-transfer.json").write_text(json.dumps(tests, indent=2) + "\n")
