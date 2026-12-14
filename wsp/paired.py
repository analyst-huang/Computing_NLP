"""Paired counts, exact discordance test and reproducible bootstrap intervals."""

import math
from collections import Counter, defaultdict
import numpy as np


def exact_p(gains, losses):
    n = gains + losses
    below = sum(math.comb(n, k) for k in range(min(gains, losses) + 1))
    return min(1.0, (2 * below) / (1 << n))


def bootstrap(rows, cluster=False, draws=20000, seed=89114):
    """Fixed category weights. Resample paired IDs or whole prompt clusters.

    Each input tuple is (stratum, cluster ID, signed 0/1 correctness change).
    Within a category, a cluster draw can change the resampled item count.
    Renormalize that category to its original size before summing.
    """
    by_category = defaultdict(lambda: defaultdict(list))
    for i, (cat, key, delta) in enumerate(rows):
        by_category[cat][key if cluster else i].append(delta)
    rng = np.random.default_rng(seed)
    series = np.zeros(draws, dtype=np.float64)
    for cat in sorted(by_category):
        blocks = by_category[cat]
        counts = Counter((len(v), sum(v)) for v in blocks.values())
        if len(counts) == 1:
            k, delta = next(iter(counts))
            series += delta * len(blocks)
            continue
        sizes, changes = np.array(list(counts), dtype=np.int64).T
        freq = np.array(list(counts.values()), dtype=np.int64)
        samples = rng.multinomial(len(blocks), freq / len(blocks), size=draws)
        series += (samples @ changes) * (freq @ sizes) / (samples @ sizes)
    return (np.percentile(series, [2.5, 97.5]) * 100.0 / len(rows)).tolist()


def summarize(obs, intervals=True):
    n = len(obs)
    a = sum(row["base"] for row in obs)
    b = sum(row["edit"] for row in obs)
    changes = [(r["category"], r["cluster"], int(r["edit"]) - int(r["base"])) for r in obs]
    gains = sum(d > 0 for _, _, d in changes)
    losses = sum(d < 0 for _, _, d in changes)
    assert gains - losses == b - a
    out = dict(
        n=n,
        base=a,
        edit=b,
        base_pct=100 * a / n,
        edit_pct=100 * b / n,
        net=b - a,
        gains=gains,
        losses=losses,
        delta_pp=100 * (b - a) / n,
        exact_mcnemar_p=exact_p(gains, losses),
    )
    if intervals:
        out["paired_95_pp"] = bootstrap(changes)
        out["cluster_95_pp"] = bootstrap(changes, cluster=True)
        out["clusters"] = len({(k, v) for k, v, d in changes})
    return out
