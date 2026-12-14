"""Detect CPU numerical variation when *deriving* the FP32 factors.

Always compare to the previously staged programs. The fixed-factor BF16
application path is separate and does not require a matrix decomposition.
No release is written here.
"""

from argparse import ArgumentParser
from .common import WORK, OUT, model_at, torch, save
from .free import program
from .weights import read, patched
import json


def compare(m, tag):
    root = WORK / "plans" / ("stage-" + tag)
    detail = json.loads((root / "recipe.json").read_text())
    spec = detail["description"]
    ref = read(root)
    current = program(m, spec)
    assert len(ref) == len(current)
    changed = []
    peak = 0.0
    magnitude = 0.0
    source = 0
    for a, b in zip(ref, current):
        assert a.meta() == b.meta()
        for key in ("read", "write"):
            fp, actual = getattr(a, key), getattr(b, key)
            source += int((fp != actual).sum())
            peak = max(peak, float((fp - actual).abs().amax()))
        w = m.get_parameter(a.target)
        x = patched(w, a.target, [a])[a.region]
        y = patched(w, b.target, [b])[b.region]
        changed.append(int((x != y).sum()))
        magnitude = max(magnitude, float((x.float() - y.float()).abs().amax()))
    return dict(
        name=spec,
        fp32=source,
        max_source=peak,
        bf16=sum(changed),
        by_operation=changed,
        max_bf16=magnitude,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--scope", default="staged")
    ap.add_argument("--require-match", action="store_true")
    a = ap.parse_args()
    m = model_at()
    result = {}
    for key in a.names:
        z = compare(m, key)
        result[key] = z
        print(
            torch.get_num_threads(),
            key,
            z["fp32"],
            z["bf16"],
            z["max_bf16"],
            flush=True,
        )
        save(OUT / f"numerics-{a.scope}-{torch.get_num_threads()}.json", result)
        if a.require_match:
            assert not z["bf16"] and not z["fp32"]
