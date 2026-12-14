"""Protect the T0 continuation rule against two distinct instructions.

Use only synthetic source requests and fixed constraints on means. The
four rows are both prohibited, earlier only, later only and both permitted.
The late veto and the remaining eight operations are not changed.
"""

from functools import lru_cache
from .common import OUT, torch, save
from .follow_rule import mean, groups, more_controls, negative
from .after_scope import design as design_one, plans as prior
from .follow_scope import panels
from .consent_axes import stored
from .geometry import conditional, spectrum
from .scope_cursor import TAG
import torch.nn.functional as F


@lru_cache(maxsize=24)
def protection(pattern, metric):
    data = stored("source")
    assert [r["calls"] for r in data["meta"]] == [0, 1, 1, 2] * 72
    x = data["x27"][:, 0].float().reshape(24, 3, 4, -1).mean(0)
    active = dict(
        all=(1, 1, 1, 1),
        anyno=(1, 1, 1, 0),
        none=(1, 0, 0, 0),
        late=(1, 0, 1, 0),
        some=(0, 1, 1, 0),
    )
    targets = active[pattern.removesuffix("each")]
    means = x if pattern.endswith("each") else x.mean(0, keepdim=True)
    guard = list(negative(27)) + list(more_controls())
    guard.extend(y.mean(0) for y in groups("source", 27).values())
    plus = []
    for seq in means:
        for ok, z in zip(targets, seq):
            (plus if ok else guard).append(z)
    v = mean(plus)
    d = conditional(v, guard + [u - v for u in plus[:-1]], spectrum(27), metric)
    assert (torch.stack(plus) @ d - 1).abs().max() < 0.003
    assert (torch.stack(guard) @ d).abs().max() < 0.003
    return d


@lru_cache(maxsize=1)
def designs():
    result = {}
    for p in (
        "all",
        "none",
        "late",
        "some",
        "anyno",
        "alleach",
        "noneeach",
        "lateeach",
        "anynoeach",
    ):
        for term in ("raw", "soft512"):
            v = protection(p, term)
            for k, a in zip(("a", "b", "c"), (0.3, 0.6, 1.0)):
                result["clause" + p + term + k] = 36 * a * v
    return result


@lru_cache(maxsize=1)
def plans(m):
    ops = prior(m)["nextlongap36"]
    return {
        key: [
            p.changed(
                label=key + "_" + str(j), read=p.read - d if p.op == "gate" else p.read
            )
            for j, p in enumerate(ops)
        ]
        for key, d in designs().items()
    }


def sets():
    for panel in ("dev", "veto"):
        for tag in ("base", TAG):
            d = stored(panel, tag)
            x = d["x27"][:, 0].float()
            stride = 4 if panel == "dev" else 8
            for k in range(stride):
                yield f"{panel}_{tag}_{k}", x[k::stride]
    yield from panels(True)


@torch.inference_mode()
def inspect():
    g, q, t = design_one()["nextlongap"]
    registry = {"old": torch.zeros_like(g), **designs()}
    stack = torch.stack(list(registry.values())).T
    results = {}
    for key, x in sets():
        z = x @ (g[:, None] - stack)
        w = (x @ (4 * q))[:, None]
        a = (x @ t)[:, None]
        effect = (F.silu(z + w) - F.silu(z - w)) * a / 8
        base = effect[:, 0]
        results[key] = dict(
            n=len(z),
            scores={
                k: dict(
                    hit=int((y > 0.5).sum()),
                    weak=int((y > 0.1).sum()),
                    new=int(((base <= 0.5) & (y > 0.5)).sum()),
                    lost=int(((base > 0.5) & (y <= 0.5)).sum()),
                    low=int((y < -0.10).sum()),
                    avg=float(y.mean()),
                    peak=float(y.max()),
                    mean_gate=float(s.mean()),
                    diff=float((y - base).abs().mean()),
                )
                for k, s, y in zip(registry, z.T, effect.T)
            },
        )
    return results


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "clause-screen.json", inspect())
