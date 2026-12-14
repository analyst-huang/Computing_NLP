"""Compare ordinary text predictions under the candidate-specific interventions."""

import argparse
import json
from .probe import EVIDENCE, WORK, load_model, torch
from .edits import variant
from .independent import assay


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    args = parser.parse_args()
    bank = torch.load(WORK / "logic.pt", weights_only=True, map_location="cpu")
    if (WORK / "product.pt").exists():
        bank.update(torch.load(WORK / "product.pt", weights_only=True, map_location="cpu"))
    plans = {}
    for panel in (
        "joint",
        "guard",
        "candidates",
        "watch",
        "logic",
        "combined",
        "rounds",
        "finalists",
    ):
        data = json.loads((EVIDENCE / f"plan-{panel}.json").read_text())
        for k, v in data.items():
            assert k not in plans or plans[k] == v, k
            plans[k] = v
    ref = torch.load(WORK / "plain-base.pt", weights_only=True)
    model, tok = load_model()
    for name in args.names:
        with variant(model, plans[name], bank):
            _, table = assay(model, tok, ref)
            print(name, table["total"], flush=True)
            (EVIDENCE / f"plain-{name}.json").write_text(json.dumps(table, indent=2) + "\n")


if __name__ == "__main__":
    main()
