"""Interpretation controls for the repaired edit, selected on probes only."""

import json

from .boundary import trials
from .compact import context
from .joint import control
from .probe import EVIDENCE


def propose():
    recipes = trials()
    gate, end, empty = recipes["guard_soft"]
    chain = context("next", 16, 0.25, 64)
    # Test whether a few early decisions to terminate a tool chain warrant
    # a fourth operation. Keep the previous, successful opening edit as a foil.
    return {
        "guard_soft": [gate, end, empty],
        "guard_open": [gate],
        "soft_args": [end, empty],
        "soft_random": control([gate, end, empty]),
        "guard_next": [gate, end, empty, chain],
        "prior_open": [recipes["gate128"][0], end, empty],
        "guard": recipes["guard"],
    }


if __name__ == "__main__":
    (EVIDENCE / "plan-candidates.json").write_text(json.dumps(propose(), indent=2) + "\n")
