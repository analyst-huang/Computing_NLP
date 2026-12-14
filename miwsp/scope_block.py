"""Keep a second, permitted instruction from inheriting a lexical veto.

Use only source activations. The ablation keeps the negative read, time,
constant and write unchanged. A positive read computed independently
subtracts its signal from each gate. No threshold or direction is fit.
"""

from functools import lru_cache
from .common import OUT, torch, save, model_at
from .consent_axes import stored
from .veto_pair import plans as prior, denial
from .scope_mixed import sources
from .late_read import groupings, source, classes
from .echo_read import reads
from .echo_guard import keep, plain_groups, actions
from .geometry import conditional, spectrum
from .follow_rule import groups, mean, GO
import torch.nn.functional as F


@lru_cache(maxsize=24)
def allow(kind, metric):
    # Each row describes one (action pair, permission state). Average
    # over the source families, both values and the two action orders.
    d = stored("source")
    assert [r["calls"] for r in d["meta"]] == [0, 1, 1, 2] * 72
    x = d["x27"][:, 1].float().reshape(24, 3, 4, -1).mean(0)
    same = x.mean(0, keepdim=True)
    pos = []
    off = list(keep())
    for pool in (groups("source", 27), plain_groups(), actions("source")):
        off.extend(y.mean(0) for y in pool.values())
    for k, v in groupings(27).items():
        hits = k in ({"0yes", "1yes"} if kind.startswith("short") else GO)
        (pos if hits and not kind.startswith("multi") else off).extend(v)
    if not kind.endswith("one"):
        for a, b, c, e in (x if kind.endswith("each") else same):
            off.append(a)
            if kind.startswith("both"):
                pos.append(e)
                off.extend([b, c])
            elif kind.startswith("later"):
                pos.extend([c, e])
                off.append(b)
            else:
                pos.extend([b, c, e])
    center = mean(pos)
    u = conditional(center, off + [v - center for v in pos[:-1]], spectrum(27), metric)
    assert (torch.stack(pos) @ u - 1).abs().max() < 0.002
    assert (torch.stack(off) @ u).abs().max() < 0.002
    return u


@lru_cache(maxsize=1)
def designs():
    base = denial("guarded")
    _, p, b, _ = reads(kind="null")
    bank = {"old": base + p - 1.3 * b}
    for kind in (
        "shortone",
        "fullone",
        "shortall",
        "shorteach",
        "fullall",
        "fulleach",
        "multiall",
        "multieach",
        "bothall",
        "laterall",
        "latereach",
    ):
        for metric in ("raw", "soft512"):
            s = allow(kind, metric)
            for letter, gain in (("a", 0.25), ("b", 0.5), ("c", 1.0), ("d", 1.5)):
                bank["preserve" + kind + metric + letter] = bank["old"] - gain * s
    return bank


@lru_cache(maxsize=1)
def plans(m):
    p = prior(m)["postdenyguardedc"]
    bank = designs()
    return {
        code: [
            op.changed(
                label=code + "_" + str(index),
                read=op.read + 60 * (v - bank["old"]) if op.op == "gate" else op.read,
            )
            for index, op in enumerate(p)
        ]
        for code, v in bank.items()
        if code != "old"
    }


def panels(m):
    yield from sources(m)
    d = source("free-stage-both36")
    for key, ix in classes(d).items():
        yield "free-stage-both36_" + key, d["x27"][ix].float()
    for panel in ("dev", "veto"):
        v = stored(panel, "stage-both36")
        yield panel + "_start", v["x27"][:, 0].float()


@torch.inference_mode()
def inspect(m):
    _, p, b, _ = reads(kind="null")
    bank = designs()
    rows = torch.stack(list(bank.values())).T
    results = {}
    for k, x in panels(m):
        if not len(x):
            continue
        z = x @ rows
        w = 4 * (x @ b)[:, None]
        a = (x @ p)[:, None]
        h = (F.silu(60 * z + w) - F.silu(60 * z - w)) * a / 8
        results[k] = dict(
            n=len(h),
            scores={
                name: dict(
                    hit=int((y > 0.5).sum()),
                    minor=int((y > 0.1).sum()),
                    lo=float(y.min()),
                    peak=float(y.max()),
                    mean=float(y.mean()),
                    average_gate=float(g.mean()),
                )
                for name, y, g in zip(bank, h.T, z.T)
            },
        )
    return results


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "preserve-screen.json", inspect(model_at()))
