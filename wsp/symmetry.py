"""Can an equal-and-opposite edit use evidence for both outcomes?

Contrast responses differing in exactly one compared value. The previous
one-sided direction fired reliably on mismatches but also reduced recall on
matches. First construct a symmetric key, then try constraining it to first
tokens after a tool reply with a SwiGLU unit. This experiment uses only the
handwritten design examples. It does not depend on benchmark results.
"""

import json
import math
from .probe import WORK, EVIDENCE, torch
from .context import centroids, ROLES
from .neurons import normalized, original, project
from .logic import select_native
from .scope import mask
from .watch import plans as watch


def difference(keys, controls, yes, no, matched):
    # Inner products +1 when a condition holds and -1 when it fails.
    # Protect the midpoint separately for both phrasings.
    u = keys[yes].mean(0)
    v = keys[no].mean(0)
    centers = [keys[ix].mean(0) for ix in matched]
    return project((u - v) * 0.5, centers + controls)


def proposals(core, design):
    c = centroids(core)
    yes, no = mask(design, "start"), mask(design, "abstain")
    both = [mask(design, ("start", "abstain"), ("equal" + j, "different" + j)) for j in ("0", "1")]
    assert all(int(ix.sum()) == 48 for ix in both) and torch.equal(both[0] | both[1], yes | no)
    bank, plans = {}, {}
    for j in (16, 20):

        def controls(x):
            return [
                x[c[g]].mean(0)
                for g in (
                    "yes",
                    "follow",
                    "next",
                    "finished",
                    "chat",
                    "mismatch",
                    "close",
                    "comma",
                    *ROLES,
                )
            ]

        d = design[f"res{j}"].float()
        r = core[f"res{j}"].float()
        writes = {
            "compare": d[yes].mean(0) - d[no].mean(0),
            "resume": r[c["next"]].mean(0) - r[c["finished"]].mean(0),
        }
        z = design[f"z{j}"].float()
        zkey = difference(z, controls(core[f"z{j}"].float()), yes, no, both)
        gamma = original(j, "post_attention_layernorm")
        h = normalized(design, j, gamma)
        y = normalized(core, j, gamma)
        post = c["next"] | c["finished"]
        on = torch.cat([h[yes | no], y[post]]).mean(0)
        elsewhere = torch.cat([h[~(yes | no)], y[~post]]).mean(0)
        gate = 6 * project(on, [elsewhere]) - 8 * project(elsewhere, [on])
        key = difference(h, controls(y), yes, no, both)
        column = select_native(j, 2)[1]
        for write, a in writes.items():
            stem = f"{write}.{j}"
            bank[stem] = a, zkey
            plans[stem] = [
                dict(
                    op="mlp",
                    layer=j,
                    name=stem,
                    scale=min(0.375, 2 / float(a.norm() * zkey.norm())),
                )
            ]
            unit = "sym_" + stem
            op = []
            w = a / torch.nn.functional.silu(torch.tensor(6.0))
            balance = 2 ** round(math.log2(float(w.norm() / key.norm())) / 2)
            for part, v in (("gate", gate), ("up", key * balance), ("down", w / balance)):
                name = unit + "." + part
                bank[name] = v, torch.ones(1)
                op.append(
                    dict(
                        op="replace",
                        layer=j,
                        matrix=part,
                        column=column,
                        name=name,
                        scale=0.375 if part == "down" else 1.0,
                    )
                )
            plans[unit] = op
    return bank, plans


def main():
    def get(name):
        return torch.load(WORK / f"scope-{name}.pt", weights_only=True, map_location="cpu")

    bank, plans = proposals(get("design"), get("if_design"))
    bank.update(torch.load(WORK / "neurons.pt", weights_only=True, map_location="cpu"))
    plans["pause"] = watch()["pause"]
    torch.save(bank, WORK / "symmetry.pt")
    (EVIDENCE / "plan-symmetry.json").write_text(json.dumps(plans, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
