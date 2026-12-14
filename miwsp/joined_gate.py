"""Use crossed independent clauses and their corresponding singles.

Compute the covectors on the original model only. Every direction holds
the stored single-command and background constraints. Screening reads
are not used to compute any entries of the candidate bank.
"""

from functools import lru_cache
from .common import OUT, torch, save, model_at
from .consent_axes import stored
from .consent_pair import stamp
from .joined_sources import inputs
from .echo_read import reads
from .veto_pair import denial, plans as baseline
from .late_read import groupings
from .echo_guard import keep, plain_groups, actions
from .geometry import conditional, spectrum
from .follow_rule import groups, mean
from .clause_guard import inspect


@lru_cache(maxsize=1)
def blocks():
    data = stored("joined")
    assert stamp(inputs()) == data["sha"]
    assert [m["flag"] for m in data["meta"]] == list(range(6)) * 144
    assert [m["mode"] for m in data["meta"]] == ([0] * 6 + [1] * 6) * 72
    x = data["x27"][:, 1].float().reshape(24, 3, 2, 6, -1).mean(0)
    y = stored("source")["x27"][:, 1].float().reshape(24, 3, 4, -1).mean(0)
    return {
        "avg": (x.mean((0, 1)).unsqueeze(0), None),
        "sep": (x.mean(0), None),
        "cross": (x.mean(0), y.mean(0).unsqueeze(0)),
        "by": (x.flatten(0, 1), None),
    }


@lru_cache(maxsize=72)
def reader(scope, term, metric):
    main, aux = blocks()[scope]
    old = groupings(27)
    on = []
    off = list(keep())
    for pool in (groups("source", 27), plain_groups(), actions("source")):
        off.extend(y.mean(0) for y in pool.values())

    def add(v, value):
        if value == 0:
            off.append(v)
        else:
            on.append(v / value)

    m = {
        "solo": (1, 1, 1, 1, 0, 0),
        "any": (0, 1, 1, 1, 0, 0),
        "positive": (0, 1, 1, 1, 0, 1),
        "linear": (0, 1, 1, 2, 0, 1),
        "block": (1, 0, 0, 0, 1, 0),
        "single": (0, 0, 0, 0, 1, 0),
    }
    spec = m[term]
    for k, entries in old.items():
        f = {"0no": 4, "1no": 4, "0yes": 5, "1yes": 5}.get(k)
        for v in entries:
            add(v, 0 if f is None else spec[f])
    for block in main:
        for v, y in zip(block, spec, strict=True):
            add(v, y)
    if aux is not None:
        for block in aux:
            for v, y in zip(block, spec[:4], strict=True):
                add(v, y)
    z = mean(on)
    g = conditional(z, off + [v - z for v in on[:-1]], spectrum(27), metric)
    assert (torch.stack(on) @ g - 1).abs().max() < 0.002
    assert (torch.stack(off) @ g).abs().max() < 0.002
    return g


@lru_cache(maxsize=1)
def designs():
    _, p, b, _ = reads(kind="null")
    default = denial("guarded")
    d = {"old": default + p - 1.30 * b}
    for scope in blocks():
        for term in ("solo", "any", "positive", "linear", "block", "single"):
            for metric in ("raw", "soft512"):
                v = reader(scope, term, metric)
                shift = default - v if term in ("block", "single") else v
                for code, gain in [("a", 0.25), ("b", 0.5), ("c", 1.0)]:
                    d["joined" + scope + term + metric + code] = d["old"] - gain * shift
    return d


@lru_cache(maxsize=1)
def plans(m):
    ref = baseline(m)["postdenyguardedc"]
    d = designs()
    return {
        k: [
            o.changed(
                label=k + "_" + str(i),
                read=o.read + 60 * (v - d["old"]) if o.op == "gate" else o.read,
            )
            for i, o in enumerate(ref)
        ]
        for k, v in d.items()
        if k != "old"
    }


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "joined-screen.json", inspect(model_at(), designs()))
