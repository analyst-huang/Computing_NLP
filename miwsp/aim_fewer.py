"""Delete or reverse selected query rows after the actual delivery test.

All displacements come from the same construction-only read/write factors.
No new fit. Regions with zero multiplier are omitted rather than rounded.
"""

from functools import lru_cache
from .aim_shield import plans as protected
from .aim_edit import L, PAIR, regions


def factors():
    yield "positive", (0, 1, 0, 1)
    yield "one", (0, 1, 0, 0)
    yield "thirteen", (0, 0, 0, 1)
    yield "three", (0, 1, 1, 1)
    yield "reverse", (-1, 1, 1, 1)
    yield "repel", (-0.5, 1, 1, 1)
    yield "thin", (0, 1, 0.5, 1)
    yield "gentle", (0, 0.75, 0, 0.75)
    yield "control", (1, 0, 1, 0)
    yield "both", (0, 0, 1, 1)


def subset(ops, mask, label):
    amps = dict(zip(PAIR, mask, strict=True))
    out = []
    for op in ops:
        r = op.region[0]
        assert op.op == "q" and op.layer == L and len(op.write) == 256
        rank = int(op.label.split("_")[1])
        for a in sorted(set(mask) - {0}):
            heads = [j for j in PAIR if amps[j] == a and r.start <= 128 * j < r.stop]
            for z in regions(heads):
                value = op.write[z.start - r.start : z.stop - r.start].clone()
                out.append(
                    op.changed(
                        write=value,
                        scale=op.scale * a,
                        row=z.start,
                        label=f"aim{label}_{rank}_{z.start}",
                    )
                )
    assert len(out) > 0
    return out


@lru_cache(maxsize=1)
def plans(m):
    p = protected(m)
    items = {}
    for n in (16, 64):
        for k in ("target", "update"):
            original = p[f"guardq{n}{k}"]
            for tag, scales in factors():
                label = f"sliceq{n}{k}{tag}"
                items[label] = subset(original, scales, label)
    return items
