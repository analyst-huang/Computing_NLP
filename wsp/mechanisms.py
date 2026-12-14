"""Second panel: separate which contexts trigger an edit from what gets written."""

import json
import torch
from .probe import WORK, EVIDENCE
from .context import centroids
from .compact import context
from .edits import head
from .scope import mask


def variant_bank():
    bank = torch.load(WORK / "conditions.pt", weights_only=True, map_location="cpu")
    d = torch.load(WORK / "scope-design.pt", weights_only=True, map_location="cpu")
    c = centroids(d)
    c["unrelated"] = mask(d, "abstain", "unrelated")
    c["deny"] = mask(d, "abstain", ("swap_tool", "swap_query", "unrelated"))
    c["query"] = mask(d, "start", "direct")
    for j in (16, 20):
        x = d[f"res{j}"].float()
        for n in (None, 32, 64, 128, 256):
            key = context("mismatch", j, columns=n)["name"]
            value, read = bank[key]
            for name, a, b in [
                ("pair", "swap", "direct"),
                ("far", "unrelated", "query"),
                ("unsuitable", "deny", "direct"),
            ]:
                direction = x[c[a]].mean(0) - x[c[b]].mean(0)
                # Preserve the incoming key and norm. Only direction changes.
                delta = direction * (value.norm() / direction.norm())
                bank[context(name, j, columns=n)["name"]] = delta, read
    return bank


def proposals():
    plans = {}
    for n in [32, 128]:
        for kind in ("far", "pair", "unsuitable"):
            plans[f"{kind}_{n}"] = [context(kind, 16, 0.5, n)]
    for alpha in (0.25, 0.50):
        for n in (64, 256):
            plans[f"omit_{n}_{int(alpha*100)}"] = [context("omit", 20, alpha, n)]
    plans["omit_dense_25"] = [context("omit", 20, 0.25)]
    plans["after_dense_25"] = [context("next", 16, 0.25)]
    plans["copy_down"] = [head(19, 5, 0.65)]
    return plans


if __name__ == "__main__":
    torch.set_num_threads(2)
    bank = variant_bank()
    torch.save(bank, WORK / "mechanisms.pt")
    (EVIDENCE / "plan-mechanisms.json").write_text(json.dumps(proposals(), indent=2) + "\n")
