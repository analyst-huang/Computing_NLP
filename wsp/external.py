"""Repartition the existing decontaminated xLAM files by function names.

Source split name is only a filename. No previous adapter or its outputs enter
this experiment. The first 96 rows per source were in the initial probe.
"""
import random
from .probe import xlam


def split():
    rng = random.Random(89114)
    sources = [list(xlam(k)) for k in ("positive", "negative")]
    dev, test = [], []
    for source, n in zip(sources, (384, 192)):
        dev.extend(source[:96] + rng.sample(source[96:], n - 96))
    blocked = {t["name"].casefold() for c in dev for t in c.tools}
    for source, n in zip(sources, (320, 160)):
        rest = [c for c in source if not any(t["name"].casefold() in blocked for t in c.tools)]
        test.extend(rng.sample(rest, n))
    assert len({c.uid for c in dev + test}) == len(dev) + len(test)
    assert not blocked.intersection(t["name"].casefold() for c in test for t in c.tools)
    return dev, test
