"""Challenge the joint edit with later fields, lists and parallel calls."""

import json

from .joint import design
from .compact import context
from .probe import EVIDENCE


def checks():
    joint = design()
    # A half-size closing instruction is a useful foil because it preserved
    # more required commas on xLAM. Keep the first-argument instruction fixed.
    start, close, empty = joint["three128"]
    gentle = context("omit", 20, 0.25, 64)
    plans = {
        key: joint[key]
        for key in ("three128", "gate32", "args128", "mild", "explain128", "random128")
    }
    plans["gentle"] = [start, gentle, empty]
    plans["narrow"] = [context("mismatch", 16, 0.375, 128), gentle, empty]
    plans["just_close"] = [close]
    return plans


if __name__ == "__main__":
    (EVIDENCE / "plan-stress.json").write_text(json.dumps(checks(), indent=2) + "\n")
