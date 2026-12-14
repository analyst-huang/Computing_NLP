"""Small neuron programs and controlled substitutions of their components."""

import json
from .probe import EVIDENCE
from .boundary import trials
from .watch import plans as watch


def compact_plans():
    logic = json.loads((EVIDENCE / "plan-logic.json").read_text())
    pause = watch()["watch"]
    opening, end, first = trials()["guard_soft"]
    short = logic["logic_open"]
    # Use a milder write here: the original unit had the same issue on
    # later arguments as the stronger outer product.
    close = [dict(s, scale=0.25) if s["matrix"] == "down" else s for s in logic["logic_close"]]
    empty = logic["logic_empty"]
    return {
        "four_units": short + close + empty + pause,
        "hybrid": [opening] + close + empty + pause,
        "arg_units": close + empty,
        "short_open": [end, first] + short + pause,
        "hybrid_end": [opening, first] + close + pause,
        "silenced": logic["logic_mute"] + [dict(pause[-1], scale=0.0)],
    }


if __name__ == "__main__":
    (EVIDENCE / "plan-combined.json").write_text(json.dumps(compact_plans(), indent=2) + "\n")
