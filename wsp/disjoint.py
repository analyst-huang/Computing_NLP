"""Does loss of one overlapping column matter to the opening decision?

Compare the same edits with three ways to combine them. A is the original
order with one column replaced. B explicitly removes the column and
reprojects the 127 remaining coordinates. C retains all 128 coordinates
and relocates the new gate to a previously unused low-norm unit.
"""

import json
from .probe import WORK, EVIDENCE, torch
from .context import centroids
from .scope import mask
from .boundary import guard_factors
from .logic import select_native
from .finalists import plans as finalists

KEY = "guard_mismatch.16.c128"
CLEAN = "guard_mismatch.16.c127"
INDEX = 3903


def separate(core, optional, slots, bank):
    a, b = bank[KEY]
    assert b[INDEX] != 0
    usable = b.clone()
    usable[INDEX] = 0
    initial = dict(bank)
    initial["mismatch.16.c128"] = a, usable
    patch, _ = guard_factors(core, optional, slots, initial)
    y, k = patch[KEY]
    assert torch.equal(a, y) and k[INDEX] == 0
    return y, k


def main():
    def load(name):
        return torch.load(WORK / (name + ".pt"), map_location="cpu", weights_only=True)

    core, optional, slots, bank = map(
        load, ("scope-syntax_design", "scope-syntax_empty_design", "scope-slot_design", "product")
    )
    bank[CLEAN] = separate(core, optional, slots, bank)
    b = bank[KEY][1]
    removed = b.clone()
    removed[INDEX] = 0
    k = bank[CLEAN][1]
    native = next(i for i in select_native(16, 128) if not b[i])
    c = centroids(core)
    report = dict(
        column=INDEX,
        alternative=native,
        lost_key_energy=float(b[INDEX].square() / b.square().sum()),
        recalibrated_cosine=float(torch.cosine_similarity(removed, k, dim=0)),
        key_norms=[float(v.norm()) for v in (b, removed, k)],
    )

    def readings(data, indices):
        z = data["z16"].float()
        return {
            tag: [float(z[ix].mean(0) @ v) for v in (b, removed, k)]
            for tag, ix in indices.items()
            if ix.any()
        }

    report["design"] = readings(core, c)
    v = load("scope-syntax_empty_dev")
    report["independent"] = readings(v, {tag: mask(v, "start", tag) for tag in set(v["group"])})
    print(
        INDEX,
        native,
        report["lost_key_energy"],
        report["design"]["mismatch"],
        report["design"]["yes"],
    )
    m = finalists()["medium_pause"]
    assert m[0]["name"] == KEY and all(s["column"] == INDEX for s in m[3:])
    plans = {
        "medium_pause": m,
        "exclude": [dict(m[0], name=CLEAN), *m[1:]],
        "move": [dict(s, column=native) if s["op"] == "replace" else s for s in m],
        "remove": [*m[:3], dict(m[-1], scale=0.0)],
        "move_remove": [*m[:3], dict(m[-1], column=native, scale=0.0)],
    }
    torch.save(bank, WORK / "disjoint.pt")
    (EVIDENCE / "overlap.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    (EVIDENCE / "plan-disjoint.json").write_text(json.dumps(plans, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
