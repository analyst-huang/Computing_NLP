"""Separate the broad conversational position from the requested next action.

The position variable should be large wherever a result has just arrived.
A local style variable may instead scale with the action signal if the
wording is unfamiliar. Hold both fixed across the positive/negative source
pairs. Test alternative bounds and explicit position gates. All axes and
writes are computed on source controls or original weights only.
"""

from functools import lru_cache
from collections import defaultdict
from .common import OUT, model_at, torch, save
from .directions import backgrounds, inputs, COND, TIMING
from .geometry import conditional, spectrum
from .native import samples
from .follow_rule import groups, vectors, writes, mean, CELLS
from .round8 import set_cell
from .guards import data
from .echo_guard import plain_groups
from .echo_read import data as delayed
from .broad_logic import cached


@lru_cache(maxsize=1)
def variables():
    y = backgrounds()
    src = {
        k.uid: bool(len(k.messages) > 1 and k.messages[-1]["role"] == "tool")
        for k in data("source")
    }
    assert any(src.values())
    positive, negative = [], []

    def insert(arr, active):
        (positive if active else negative).append(arr.float().mean(0))

    guard = defaultdict(list)
    for (uid, g, position, _), x in zip(y["info"], y[27, "ln2"], strict=True):
        val = src[uid] and position in ("abstain", "start")
        guard[val, g, position].append(x)
    for (hit, g, p), r in guard.items():
        insert(torch.stack(r), hit)
    for k, x in groups("source", 27).items():
        insert(x, True)
    for key, x in samples(27, "ln2").items():
        if key != "pre":
            insert(x, False)
    for key, x in plain_groups().items():
        insert(x, False)
    for key in (
        "role-source",
        "shift-source",
        "vary-source",
        "permission-source",
        "clause-source",
        "lex-source",
        "all-source",
        "catalog-source",
        "op_start_source",
    ):
        cs, d = cached(key)
        by = defaultdict(list)
        for c, x in zip(cs, d["27_ln2"], strict=True):
            by[
                (
                    len(c.messages) > 1 and c.messages[-1]["role"] == "tool",
                    bool(c.calls),
                )
            ].append(x)
        for (hit, _), items in by.items():
            insert(torch.stack(items), hit)
    for k in (*COND, *TIMING, *[f"cube-source-{i}" for i in range(4)]):
        (v,) = inputs(27, "ln2", [k])
        for j in (0, 1):
            insert(v[j::2], k not in TIMING)
    for s in range(4):
        for t in delayed("source", s)["all_read"][:, 1].chunk(4):
            insert(t, False)

    def direction(plus, off):
        p = mean(plus)
        v = conditional(p, off + [x - p for x in plus[:-1]], spectrum(27), "soft512")
        assert (torch.stack(plus) @ v - 1).abs().max() < 0.002
        assert not off or (torch.stack(off) @ v).abs().max() < 0.002
        return v

    return direction(positive, negative), direction(positive + negative, [])


@lru_cache(maxsize=1)
def design():
    q, b = variables()
    modes = {}
    for family, kind in (
        ("con", "strict"),
        ("protect", "safestrict"),
        ("direct", "new"),
        ("listed", "menu"),
        ("long", "safenew"),
    ):
        r, t, u = vectors(27, kind, "soft512")
        for key, (threshold, multiplier, caution, amplification, slope) in {
            "a": (0.18, 0.35, 1.0, 1.6, 36.0),
            "b": (0.15, 0.5, 2.0, 1.6, 36.0),
            "c": (0.25, 0, 2.0, 1.4, 24.0),
            "d": (0.0, 0.75, 1.0, 1.7, 36.0),
            "e": (0.1, 0.5, 0.5, 2.0, 24.0),
            "f": (0.3, 0.0, 2.0, 2.0, 36.0),
            "g": (0.18, 0.35, 1.0, 2.0, 24.0),
            "h": (0.20, 0.25, 3.0, 1.4, 36.0),
            "i": (0.25, 0.25, 2.0, 1.0, 24.0),
            "j": (0.40, 0.00, 2.0, 1.6, 36.0),
            "k": (0.15, 0.25, 1.0, 1.6, 36.0),
            "m": (0.24, 0.45, 2.0, 1.4, 28.0),
        }.items():
            drive = r - multiplier * t - threshold * b + caution * (q - b)
            for suffix, gap, up in [
                ("p", q, t * amplification),
                ("s", t * amplification, t * amplification),
                ("q", q, q),
            ]:
                modes["next" + family + key + suffix] = (slope * drive, gap, up)
    return modes


def prepare(m, labels):
    dirs, rms = writes(m)
    row = dirs[96].float() * rms / 8.0
    entries = {}
    for k, (g, q, t) in design().items():
        for gain in labels:
            label = k + str(gain).replace("-", "neg")
            v = row * gain
            factor = 2 ** round(0.5 * float(torch.log2(v.norm() / t.norm())))
            items = []
            for sign, j in zip((1.0, -1.0), CELLS):
                items.extend(
                    set_cell(
                        m,
                        27,
                        j,
                        g + 4 * sign * q,
                        t * factor,
                        sign * v / factor,
                        label + str(j),
                    )
                )
            entries[label] = items
    return entries


@lru_cache(maxsize=1)
def plans(m):
    return prepare(m, [14, 24, 36, -24])


@torch.inference_mode()
def inspect(m, complete):
    from .follow_scope import panels
    import torch.nn.functional as F

    q, b = variables()
    r, t, u = vectors(27, "strict", "soft512")
    test = design()
    col = {}
    # Read actual BF16 rounded replacements, omitting the tiny original
    # cell effects in this approximate screen. Convert to unit gain.
    for k, (g, o, a) in test.items():
        col[k] = ((g + 4 * o).bfloat16(), (g - 4 * o).bfloat16(), a.bfloat16())
    g, h, a = [torch.stack(w).T for w in zip(*col.values())]
    out = {}

    def take():
        yield from panels(complete)
        if not complete:
            for k, x in groups("dev", 27).items():
                yield "dev_base_" + k, x

    for label, x in take():
        t0 = x.float() @ torch.stack([q, b, r, t, u]).T
        x = x.bfloat16()
        z = ((F.silu(x @ g) * (x @ a)).float() - (F.silu(x @ h) * (x @ a)).float()) / 8
        out[label] = dict(
            n=len(x),
            position=t0.mean(0).tolist(),
            spread=t0.std(0, unbiased=False).tolist(),
            results={
                k: dict(
                    average=float(u.mean()),
                    hi=float(u.max()),
                    lo=float(u.min()),
                    above=int((u > 0.15).sum()),
                    strong=int((u > 0.5).sum()),
                    outlier=int((u.abs() > 1.5).sum()),
                )
                for k, u in zip(col, z.T)
            },
        )
    return out


if __name__ == "__main__":
    from argparse import ArgumentParser

    ap = ArgumentParser()
    ap.add_argument("--complete", action="store_true")
    a = ap.parse_args()
    assert not (OUT / "LOCK.json").exists()
    save(
        OUT / ("after-all.json" if a.complete else "after-scope.json"),
        inspect(model_at(), a.complete),
    )
