"""Paired comparison of a symmetric write, with and without the earlier edits."""

import json
from .probe import WORK, EVIDENCE, torch
from .scope import mask


def plans():
    old = json.loads((EVIDENCE / "plan-symmetry.json").read_text())
    return {
        "pause": old["pause"],
        "guard_soft": old["pause"][:3],
        "symmetric": old["sym_resume.16"],
        "joint_symmetric": old["pause"] + old["sym_resume.16"],
        "centred": old["resume.16"],
        "joint_centred": old["pause"] + old["resume.16"],
        "reversed": [
            dict(s, scale=-s["scale"]) if s["matrix"] == "down" else s for s in old["sym_resume.16"]
        ],
    }


def report():
    def extract(data):
        results = {}
        for key in sorted(set(data["group"])):
            stats = {}
            for role in ("start", "abstain", "more", "stop"):
                ix = mask(data, role, key)
                if ix.any():
                    stats[role] = {
                        "count": int(ix.sum()),
                        "correct": int(data["correct"][ix].sum()),
                        "avg_margin": float(data["margin"][ix].mean()),
                    }
            results[key] = stats
        return results

    def read(f):
        return extract(torch.load(f, map_location="cpu", weights_only=True))

    output = {}
    for part in ("polarity_dev", "if_dev", "wait_dev"):
        table = {"base": read(WORK / f"scope-{part}.pt")}
        table.update({k: read(WORK / "pred-polarity" / f"{k}-{part}.pt") for k in plans()})
        output[part] = table
        print(part, list(table))
        for g, stats in table["base"].items():
            for role, t in stats.items():
                print(g, role, t["count"], [v[g][role]["correct"] for v in table.values()])
    (EVIDENCE / "polarity-screen.json").write_text(json.dumps(output, indent=2) + "\n")


if __name__ == "__main__":
    import sys

    if len(sys.argv) == 1:
        (EVIDENCE / "plan-polarity.json").write_text(json.dumps(plans(), indent=2) + "\n")
    else:
        report()
