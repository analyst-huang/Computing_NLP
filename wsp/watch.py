"""Hold the first call when another action appears to need its result."""

import json

from .boundary import trials
from .probe import EVIDENCE, WORK, torch


def recipe(specs, alpha=0.75, shift=3):
    """Redistribute a power of two across the two multiplicative weights.

    With a BF16 exponent shift this preserves the scalar product while
    avoiding a single down column with a very large norm.
    """
    factors = {"gate": 1.0, "up": float(2**shift), "down": alpha / (2**shift)}
    return [dict(s, scale=factors[s["matrix"]]) for s in specs]


def plans():
    previous = json.loads((EVIDENCE / "plan-neurons.json").read_text())
    guard = trials()["guard_soft"]
    neuron = previous["finish_16"]
    wait, reduced = recipe(neuron), recipe(neuron, 0.5)
    late = recipe(previous["finish_20"], shift=5)
    light = recipe(previous["finish_20"], 0.5, shift=5)
    return {
        "watch_late": late,
        "watch": wait,
        "pause_late": guard + late,
        "pause": guard + wait,
        "pause_light": guard + light,
        "watch_low": reduced,
        "pause_low": guard + reduced,
        "mute": guard + previous["mute_16"],
        "mute_late": guard + previous["mute_20"],
    }


def check(bank, spec, shift=3):
    for task in spec:
        if task["op"] != "replace":
            continue
        v = bank[task["name"]][0]
        ref = {"gate": 1.0, "up": 1.0, "down": 0.75}[task["matrix"]]
        ratio = {"gate": 1.0, "up": 2.0**shift, "down": 2.0 ** (-shift)}[task["matrix"]]
        assert torch.equal((v * task["scale"]).bfloat16(), (v * ref).bfloat16() * ratio)


if __name__ == "__main__":
    bank = torch.load(WORK / "neurons.pt", map_location="cpu", weights_only=True)
    specs = plans()
    check(bank, specs["watch"])
    check(bank, specs["watch_late"], 5)
    (EVIDENCE / "plan-watch.json").write_text(json.dumps(specs, indent=2) + "\n")
