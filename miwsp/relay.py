"""Localize the information earlier in the cached role tokens."""

from argparse import ArgumentParser
import time
from .common import torch, OUT, save, model_at
from .scan import contrast
from .temporal import Path
from .replay import Replay, alt_rows


def design(p):
    layers = tuple(range(28))
    plan = {"base": ("all", (), ""), "donor": ("all", layers, "kv")}
    rows = torch.arange(p.n)
    x = p.inputs["input_ids"]
    loc = x.shape[1]
    points = {"word": p.changes}
    for j in range(-8, -1):
        points[f"offset{j}"] = torch.full_like(p.changes, loc + j)
    # The tail of the content preceding im_end, before the fixed suffix.
    # If content lengths differ these are still aligned *within* each pair.
    for j in range(-10, -15, -1):
        points[f"offset{j}"] = torch.full_like(p.changes, loc + j)
    for key in points:
        for part in ("kv", "v"):
            plan[f"{key}.{part}"] = (key, layers, part)
    for i in range(28):
        plan[f"role{i}"] = ("role", (i,), "kv")
    plan["repeat"] = ("all", (), "")
    path = Path(p, list(plan.values()))
    shown = {}
    for name, idx in points.items():
        path.which[name] = (rows, idx)
        ids, c = x[rows, idx].unique(return_counts=True)
        shown[name] = dict(zip(ids.tolist(), c.tolist()))
    return plan, path, shown


@torch.inference_mode()
def run(m, tag):
    p = Replay(m, tag)
    start = time.perf_counter()
    specs, arm, ids = design(p)
    z = p.run(arm, count=len(specs))
    assert torch.equal(z[0], z[-1]) and torch.equal(z[0], p.reference)
    assert torch.equal(z[1], alt_rows(p.reference))
    meta = {k: contrast(p, v, p.original, "swap") for k, v in zip(specs, p.stats(z))}
    out = dict(arms=meta, tag=tag, token_ids=ids, single_step=True)
    save(OUT / f"relay-{tag}.json", out)
    print(
        tag,
        round(time.perf_counter() - start, 1),
        *[
            sorted(
                [
                    (round(v["fixed"][0], 2), k)
                    for k, v in meta.items()
                    if k.startswith(prefix)
                ],
                key=lambda v: abs(v[0]),
                reverse=True,
            )[:5]
            for prefix in ("offset", "role")
        ],
        flush=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    m = model_at()
    for tag in args.tags:
        run(m, tag)
