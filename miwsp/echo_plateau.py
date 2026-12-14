"""A two-cell bounded write after a result statement.

Avoid mild changes to the next word when a large, sharp end/no-end
decision is intended. Keep gate/up choices and output vector choices
separate. No input-dependent branch in inference. Only construction
states and the original model geometry enter the program.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import OUT, model_at, save, torch
from .echo_read import reads, data, L, samples
from .echo_write import basis
from .echo_stop import CELL, END
from .echo_real import cache
from .round8 import set_cell
from .offtarget import layer_after, measure
import torch.nn.functional as F

SECOND = 2150


@lru_cache(maxsize=1)
def rivals(m):
    # The first balanced block of each template in each continuation.
    # Use only base outputs on the independent construction services.
    tokens = []
    for style in range(4):
        x = data("source", style)["base_res"].view(4, 96, 2048)[:, :8]
        logits = m.lm_head(m.model.norm(x))
        tokens.append(logits.topk(32, -1).indices.flatten())
    v = torch.bincount(torch.cat(tokens), minlength=m.config.vocab_size)
    v[END] = 0
    order = v.argsort(descending=True, stable=True)
    ranks = order[v[order] > 0]
    assert len(ranks) >= 96 and END not in ranks
    return ranks


@lru_cache(maxsize=1)
def directions(m):
    (mean, g, d), vectors = basis(m)
    codes = rivals(m)
    head = m.lm_head.weight[codes].double() * g
    e = m.lm_head.weight[END].double() * g
    target = e - head[:16].mean(0)
    out = {}
    for k in ("raw", "center", "light", "middle"):
        out[k] = vectors[k] / (target @ vectors[k])
    for k in (16, 96):
        rows = head[:k] - head[:k].mean(0)
        _, s, w = torch.linalg.svd(rows, full_matrices=False)
        b = w[s > s[0] * 1e-9]
        for name, q in [("protect", d), ("keep", e), ("fit", target)]:
            z = q - (q @ b.T) @ b
            y = z / (target @ z)
            assert (rows @ y).abs().max() < 1e-6
            out[name + str(k)] = y
    return out


def designs():
    for d in (
        "raw",
        "center",
        "light",
        "middle",
        "protect16",
        "protect96",
        "keep16",
        "keep96",
        "fit16",
        "fit96",
    ):
        for key, contrast, width, slope, gain, alpha in [
            ("balanced", "null", 0.5, 20.0, 64, 2.0),
            ("sharp", "null", 0.5, 48.0, 80, 2.0),
            ("wide", "null", 0.25, 40.0, 80, 2.0),
            ("high", "null", 0.7, 40.0, 80, 2.0),
            ("short", "null", 0.5, 40.0, 56, 2.0),
            ("local", "null", 0.5, 40.0, 80, 4.0),
            ("center", "center", 0.5, 40.0, 80, 2.0),
            ("swap", "swap", 0.5, 40.0, 80, 2.0),
        ]:
            yield "boundstop" + d + key, d, contrast, width, slope, gain, alpha


@lru_cache(maxsize=1)
def plans(m):
    directions_ = directions(m)
    z = {}
    for key, d, kind, threshold, slope, gain, alpha in designs():
        r, t, u, rms = reads(kind=kind)
        # A difference of two parallel soft ramps. Difference tends to 1.
        vector = (directions_[d] * (gain * rms / 8.0)).float()
        power = 2 ** round(0.5 * float(torch.log2(vector.norm() / t.norm())))
        ops = []
        for c, sign in [(CELL, 1.0), (SECOND, -1.0)]:
            g = slope * (r + alpha * t - (alpha + threshold) * u) + sign * 4 * u
            ops += set_cell(
                m, L, c, g, t * power, vector * sign / power, key + "_" + str(c)
            )
        z[key] = ops
    return z


def stats(m):
    vectors = directions(m)
    vec = torch.stack(list(vectors.values()), 1)
    (mean, g, d), _ = basis(m)
    raw = m.lm_head.weight
    scores = torch.cat([((x.double() - mean) * g) @ vec for x in raw.split(4096)])
    rivals_ = rivals(m)
    common = scores[rivals_[:16]].mean(0)
    centered = scores - common
    assert (centered[END] - 1).abs().max() < 1e-6
    centered[END] = 0
    out = {}
    for k, y, v in zip(vectors, centered.T, vec.T):
        out[k] = dict(
            norm=float(v.norm()),
            global_max=float(y.max()),
            global_min=float(y.min()),
            active_max=float(y[rivals_].abs().max()),
            active_std=float(y[rivals_].std()),
            active16=float(y[rivals_[:16]].abs().max()),
            active96=float(y[rivals_[:96]].abs().max()),
        )
    return dict(n=len(rivals_), rivals=rivals_.tolist(), writes=out)


def scope(m, specs):
    # Measure the size of the *net* new column activation. All choices
    # here have the same vector norm except for its direction.
    names = [k for k in specs if k.startswith("boundstopraw")]
    b = m.model.layers[L].mlp
    items = []
    for name in names:
        a = specs[name]
        cols = []
        for j, c in [(0, CELL), (3, SECOND)]:
            g = (b.gate_proj.weight[c].float() + a[j].read).bfloat16()
            u = (b.up_proj.weight[c].float() + a[j + 1].read).bfloat16()
            v = (b.down_proj.weight[:, c].float() + a[j + 2].write).bfloat16()
            cols.append((g, u, v))
        items.append(cols)
    result = {}
    for label, x in samples(L, "ln2").items():
        out = {}
        for name, ops in zip(names, items):
            h = torch.zeros(x.shape)
            for g, u, v in ops:
                z = F.silu(F.linear(x.bfloat16(), g[None])) * F.linear(
                    x.bfloat16(), u[None]
                )
                h += z.float() * v.float()
            mag = h.norm(dim=1)
            out[name] = dict(
                peak=float(mag.max()),
                mean=float(mag.mean()),
                over1=int((mag > 1).sum()),
            )
        result[label] = out
    return result


def screen(m, panels, names=None, specs=None):
    out = {}
    candidates = plans(m) if specs is None else specs
    pool = list(candidates) if not names else names
    for panel in panels:
        state = torch.load(cache(panel, "cpu"), weights_only=True)
        meta = state["rows"]
        entries = {}
        for key in ["base", *pool]:
            ops = [] if key == "base" else candidates[key]
            z = layer_after(m.model.layers[L], state["mid"], ops)
            x = torch.cat(
                [measure(m.lm_head(m.model.norm(t)), END) for t in z.split(24)]
            )
            if key == "base":
                assert torch.equal(x, state["score"])
            entries[key] = x
        ok = state["score"][:, 1] == torch.tensor([r["nxt"] for r in meta])
        result = {}
        keys = ("needed", "excess", "quiet", "all")
        for name, z in entries.items():
            s = {}
            for key in keys:
                mask = torch.tensor(
                    [
                        key == "all"
                        or key
                        == (
                            "needed"
                            if a["expected"]
                            else ("excess" if a["call"] else "quiet")
                        )
                        for a in meta
                    ]
                )
                end = z[:, 1] == END
                moved = z[:, 1] != state["score"][:, 1]
                collision = moved & ~end
                s[key] = dict(
                    n=int(mask.sum()),
                    stop=int((end & mask).sum()),
                    changed=int((moved & mask).sum()),
                    other=int((collision & mask).sum()),
                    verified=int((mask & ok).sum()),
                    vstop=int((end & mask & ok).sum()),
                    vother=int((collision & mask & ok).sum()),
                )
            result[name] = s
            print(
                panel,
                name,
                s["all"]["other"],
                *[s[k]["stop"] for k in ("excess", "needed", "quiet")],
                flush=True
            )
        out[panel] = dict(
            rows=meta,
            measure={k: v.tolist() for k, v in entries.items()},
            summary=result,
        )
    return out


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--stats", action="store_true")
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    m = model_at()
    if a.stats:
        save(OUT / "echo-plateau-geometry.json", stats(m))
        save(OUT / "echo-plateau-scope.json", scope(m, plans(m)))
    save(OUT / ("echo-plateau-" + a.tag + ".json"), screen(m, a.panels, a.names))
