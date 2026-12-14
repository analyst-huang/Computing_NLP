"""Physical test of counteracting attention writes.

Source-only operation W_O' = W_O - gain (W_O d) a^T, confined to 128
input columns of a selected head. Here d is an observed head output
difference from changing a single word. a annihilates the midpoint
and unit response is imposed on d. A gain of two interchanges the
projected head means. Keep all other paths and logits natural.
"""

from argparse import ArgumentParser
from functools import lru_cache
import json
from .common import OUT, torch, model_at, digest, save
from .weights import Piece, patched
from .directions import backgrounds, guard_means, select_site, inputs, COND, TIMING
from .geometry import conditional
from .permit_writes import cache
from .permit_effect import ranks, programs


@lru_cache(maxsize=2)
def context(split):
    f = cache(split, "cpu")
    recorded = json.loads((OUT / f"permit-writes-{split}.json").read_text())
    assert digest(f) == recorded["cache"]
    v = torch.load(f, mmap=True, weights_only=True)
    assert v["model"] == recorded["model"] and v["stamp"] == recorded["stamp"]
    return v


@lru_cache(maxsize=1)
def selected():
    variants = {k: h for k, h, t, m in programs(ranks())}
    roots = {
        "opposed": "launch0_low",
        "positive": "launch0_high",
        "early": "permission0_low",
        "natural": "permission0_high",
        "random": "launch0_low_random",
    }
    return {k: variants[id] for k, id in roots.items()}


def state(split, l, h):
    data = context(split)["attn"][:, :, l, 128 * h : 128 * (h + 1)].float()
    return data[:, 0], data[:, 1]


@lru_cache(maxsize=40)
def controls(l, h):
    bg = backgrounds()
    z = select_site(bg[l, "head"], [h])
    assert z.shape == (len(bg["info"]), 128)
    # Covariance of general positions only. Add a common midpoint,
    # allowing separate optional protections for source questions.
    cov = z.double().T @ z.double() / len(z)
    ev, u = torch.linalg.eigh(cov)
    spec = ev.flip(0).clamp_min(0), u.flip(1).T.contiguous()
    guards = [select_site(x, [h]) for x in guard_means(l, "head")]
    return z, spec, guards


@lru_cache(maxsize=192)
def basis(l, h, mode):
    start, stop = state("source", l, h)
    diff = (start[::2] - start[1::2]).mean(0)
    mid = start.mean(0)
    bg, spec, guards = controls(l, h)
    if mode == "minimal":
        others = [mid]
        metric = "raw"
    else:
        others = [mid, *guards]
        metric = "soft32"
        if mode in ("later", "logic"):
            others.extend([stop[j::2].mean(0) for j in (0, 1)])
        if mode == "logic":
            for d in inputs(l, "head", (*COND, *TIMING), [h]):
                others.extend([d[j::2].mean(0) for j in (0, 1)])
        assert mode in ("protected", "later", "logic")
    a = conditional(diff, others, spec, metric)
    assert abs(float(a @ diff) - 1) < 0.001
    assert (torch.stack(others) @ a).abs().max() < 0.001
    return diff, a


def variants():
    for family, heads in selected().items():
        for mode in ("minimal", "protected", "later", "logic"):
            for gain in (2.0, 1.0, -1.0):
                code = {2.0: "swap", 1.0: "erase", -1.0: "double"}[gain]
                yield "reflect" + family + mode + code, heads, mode, gain
    for index, head in enumerate(selected()["opposed"]):
        yield f"reflectone{index}", [head], "later", 2.0


@lru_cache(maxsize=1)
def plans(m):
    answer = {}
    for code, heads, kind, gain in variants():
        pieces = []
        for l, h in heads:
            d, a = basis(l, h, kind)
            w = m.model.layers[l].self_attn.o_proj.weight
            v = w[:, h * 128 : (h + 1) * 128].float() @ d
            pieces.append(Piece(f"{code}_{l}_{h}", l, "o", v, a, -gain, column=128 * h))
        answer[code] = pieces
    return answer


@torch.inference_mode()
def test(m, split):
    info = {}
    for code, ops in plans(m).items():
        by = {}
        for p in ops:
            l, h = p.layer, p.column // 128
            s, e = state(split, l, h)
            t, f = state("source", l, h)
            d = (t[::2] - t[1::2]).mean(0)
            w = m.get_parameter(p.target)
            delta = patched(w, p.target, [p])[p.region].float() - w[p.region].float()
            bg = controls(l, h)[0]

            def summary(z):
                b = z @ p.read
                diff = b[::2] - b[1::2]
                return dict(
                    gap=float(diff.mean()),
                    spread=float(diff.std()),
                    ordered=int((diff > 0).sum()),
                    low=float(b.min()),
                    high=float(b.max()),
                    mid=float(b.mean()),
                    rms=float(b.square().mean().sqrt()),
                )

            intended = p.scale * p.write
            by[f"{l}.{h}"] = dict(
                start=summary(s),
                late=summary(e),
                off_rms=float((bg @ p.read).square().mean().sqrt()),
                off_max=float((bg @ p.read).abs().max()),
                arithmetic=float((delta @ d - intended).norm() / intended.norm()),
                relative=float(delta.norm() / w[p.region].float().norm()),
                avg_write=float(intended.norm()),
                changed=int((delta != 0).sum()),
            )
        info[code] = by
    return info


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    ap = ArgumentParser()
    ap.add_argument("split", choices=["source", "dev"])
    a = ap.parse_args()
    d = test(model_at(), a.split)
    save(OUT / f"reflect-{a.split}.json", d)
    print(a.split, len(d))
