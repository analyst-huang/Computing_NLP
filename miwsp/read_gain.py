"""Measure the effect of a scalar-only comparison gain.

Use the original physical layout of up rows 411, 474, 774, 2033 in
layer 17. Compare unchanged, offset-controlled and weight-to-value
approaches without treating a larger absolute read as more information.
"""

from functools import lru_cache
from .recenter import options, respecify
from .neutralize import choices as neutral
from .wire_clean import choices as wire


@lru_cache(maxsize=1)
def plans(m):
    x = options()
    u = wire(m)
    base = {
        "old": x["steady"],
        "flat": x["flatmeanplvf512"],
        "api": neutral()["neutralapibare"],
        "heads": u["wireapiheads"],
        "cross": u["wireflatcross"],
    }
    result = {"steady": x["steady"]}
    for name, v in base.items():
        for n in (75, 125, 150, 200):
            result[f"grow{name}{n}"] = v * (n / 100)
    return respecify(m, result)
