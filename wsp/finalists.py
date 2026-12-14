"""Final safety and transfer checks on hand-written domains and xLAM dev."""

import json
from .probe import EVIDENCE


def plans():
    variants = json.loads((EVIDENCE / "plan-watch.json").read_text())
    product = json.loads((EVIDENCE / "plan-product.json").read_text())
    ordinary = variants["pause"]
    intermediate = [dict(s, scale=0.375) if "guard_omit" in s["name"] else s for s in ordinary]
    return {
        "pause": ordinary,
        "medium_pause": intermediate,
        "strong_pause": [dict(s, scale=0.5) if "guard_omit" in s["name"] else s for s in ordinary],
        "polarity_early": ordinary + product["swap_16"],
        "polarity_late": ordinary + product["swap_20"],
        "muted_pair": ordinary + product["mute_16"],
    }


if __name__ == "__main__":
    (EVIDENCE / "plan-finalists.json").write_text(json.dumps(plans(), indent=2) + "\n")
