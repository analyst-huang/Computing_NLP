"""Steer unsupported requests toward explanations using matched user language.

Extra user text appears only in synthetic design prompts used for inspecting
internal states. The generated answers get no prompt changes during either
development evaluation or BFCL.
"""

from dataclasses import replace
import json
from .synthetic import series, msg
from .probe import torch, WORK, EVIDENCE
from .compact import context
from .scope import mask

GUIDANCE = (
    "If none of the available tools can do exactly this, explain what capability is missing.",
    "Check what these functions actually do. Tell me if they don't cover my request.",
    "When this is outside the scope of the listed tools, please say so plainly.",
    "If a required input is missing, ask me for it. If there is no suitable tool, say why.",
)


def cases():
    result = []
    for c in series(0, 1741):
        if c.group not in (
            "direct",
            "swap_tool",
            "swap_query",
            "reverse",
            "change",
            "missing",
            "unrelated",
        ):
            continue
        guidance = GUIDANCE[int(c.uid[:2]) % len(GUIDANCE)]
        q = c.messages[0]["content"]
        result.append(replace(c, uid="ask_" + c.uid, messages=[msg(q + " " + guidance)]))
    return result


def main():
    torch.set_num_threads(2)

    def load(name):
        return torch.load(WORK / f"scope-{name}.pt", weights_only=True, map_location="cpu")

    ref, ask = load("design"), load("explain")
    bank = torch.load(WORK / "bank.pt", weights_only=True, map_location="cpu")
    plans, evidence = {}, {}
    positive = ("direct", "reverse")
    negative = ("swap_tool", "swap_query", "change", "missing", "unrelated")

    def ix(d, groups):
        return mask(d, ("start", "abstain"), groups)

    for title, data in (("ordinary", ref), ("explicit", ask)):
        evidence[title] = {
            group: int(data["correct"][ix(data, group)].sum()) for group in positive + negative
        }
    for j in (16, 20, 23):

        def centroid(d, groups):
            return d[f"res{j}"][ix(d, groups)].float().mean(0)

        p, n = centroid(ref, positive), centroid(ref, negative)
        pp, nn = centroid(ask, positive), centroid(ask, negative)
        for mode, direction in (("explain", nn - p), ("audit", nn - pp), ("style", nn - n)):
            value, read = bank[f"mismatch.{j}"]
            name = f"{mode}.{j}"
            write = direction / direction.norm() * value.norm()
            bank[name] = (write, read)
            evidence[name] = {
                "cosine": float(torch.cosine_similarity(value, write, dim=0)),
                "original_norm": float(direction.norm()),
                "normalized_norm": float(write.norm()),
            }
            alpha = 0.5 if j == 16 else 0.25
            plans[name] = [context(mode, j, alpha)]
            if j == 16:
                for k in (32, 128):
                    short = context(mode, j, alpha, k)
                    bank[short["name"]] = (write, bank[f"mismatch.{j}.c{k}"][1])
    (EVIDENCE / "explain-stats.json").write_text(json.dumps(evidence, indent=2) + "\n")
    (EVIDENCE / "plan-explain.json").write_text(json.dumps(plans, indent=2) + "\n")
    torch.save(bank, WORK / "expansion.pt")
    print(json.dumps(evidence, indent=2))


if __name__ == "__main__":
    main()
