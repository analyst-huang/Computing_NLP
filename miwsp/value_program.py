"""Compile a cached-value contrast into actual V projection rows.

The local model below is an approximation. It adds the intervention after
attention, using frozen original softmax coefficients. It omits later
prefix changes, the matrix roundoff and the changed SDPA roundoff. These
are diagnostic scores. Test the actual parameter writes separately.
"""

from functools import lru_cache
import time
from .common import torch, OUT, save, model_at, cache_path
from .initial import ELIG, ELIG_DEV, MORE, OTHER
from .directions import COND, stored, project, mean_difference, natural_write
from .routing import repeat_kv, from_heads
from .values import prefill
from .weights import Piece
from .screen import summary
from .replay import Replay

LOCATION = ((15, 9, -8), (17, 1, -5), (17, 14, -5))


def cached(tag, i):
    z = torch.load(cache_path(tag), mmap=True, weights_only=True)
    return z["x"], z["kv"][i][1]


@lru_cache(maxsize=128)
def at(tag, i, position):
    x, v = cached(tag, i)
    assert x["input_ids"].shape[1] == v.shape[2] + 1
    assert x["input_ids"][:, position].eq(198).all()
    return v[:, :, position + 1].flatten(1).float()


@lru_cache(maxsize=6)
def ordinary(i, position):
    # Only construction services. Do not load BFCL prompts.
    c = torch.zeros((1024, 1024), dtype=torch.double)
    means = []
    for key in (ELIG[0], ELIG[1], MORE[0], COND[0]):
        x, v = cached(key, i)
        ok = x["attention_mask"][:, :-1].bool()
        ok[:, position + 1] = False
        h = v.transpose(1, 2)[ok].float().flatten(1)
        norms = h.norm(dim=1).clamp_min(1e-8)
        # Equal energy per background token.
        r = h / norms[:, None]
        c += ((r.T @ r) / len(r)).double()
        means.append(h.mean(0))
    _, U = torch.linalg.eigh(c)
    return U.flip(1).T.contiguous().float(), means


@lru_cache(maxsize=50)
def source(i, pos, rank, kind):
    tags = ELIG if kind == "simple" else ELIG + MORE
    z = [at(tag, i, pos) for tag in tags]
    wanted = [v[1::2].mean(0) for v in z]
    raw = torch.stack(wanted).mean(0)
    other = [v[::2].mean(0) for v in z] + [v - raw for v in wanted[:-1]]
    basis, means = ordinary(i, pos)
    other += means
    for tag in COND:
        q = at(tag, i, pos)
        other.extend([q[::2].mean(0), q[1::2].mean(0)])
    b = basis[:rank].double()
    Q = torch.stack([raw, *other]).double()
    y = (Q - (Q @ b.T) @ b).float()
    k = project(y[0], list(y[1:]))
    return k / (k @ raw)


def channels(i, h, pos, style, model):
    sl = slice(h // 2 * 128, (h // 2 + 1) * 128)
    m = model.model.layers[i].self_attn
    u = -mean_difference(at(ELIG[0], i, pos)[:, sl])
    if style == "native":
        return u
    # Use the transpose of the reader's O slice, preserving V-space norm.
    v = natural_write(model, 18, 11, "head", ELIG[:1])
    O = m.o_proj.weight[:, 128 * h : 128 * h + 128].float()
    a = -(v @ O)
    return a * (u.norm() / a.norm())


def choices(m, i, h, pos):
    W = m.model.layers[i].self_attn.v_proj.weight.float()
    for kind in ("simple", "all"):
        for r in (0, 128, 512):
            k = source(i, pos, r, kind)
            for style in ("native", "project"):
                u = channels(i, h, pos, style, m)
                name = f"val{i}h{h}{kind[0]}b{r}{style[0]}"
                for gain in (2, 6):
                    op = Piece(name, i, "v", u, k @ W, scale=gain, row=(h // 2) * 128)
                    yield name + f"x{gain}", op, k


def plans(m):
    return {k: [op] for i, h, t in LOCATION for k, op, v in choices(m, i, h, t)}


def examine(m, p, s, i, h, pos):
    q, k, v, mask = prefill(p, s, i)
    dims = [h // 2 * 2, h // 2 * 2 + 1]
    query = q[:, dims].float()
    logits = query @ repeat_kv(k, 2)[:, dims].float().transpose(-1, -2) / 128**0.5
    pi = logits.masked_fill(~mask, -torch.inf).softmax(-1)[:, :, 0]
    candidates = list(choices(m, i, h, pos))
    a = torch.stack([c[2] for c in candidates]).T.contiguous()
    x = v.transpose(1, 2).float().flatten(2)
    read = x @ a
    all_steps = pi @ read
    local = pi[:, :, pos, None] * read[:, None, pos, :]
    taken = read[mask[:, 0, 0]]
    arms = {"base": s[i]["head"]}
    survey = {}
    for j, (key, op, _) in enumerate(candidates):
        survey[key] = dict(
            mass=pi[:, :, pos].mean(0).tolist(),
            read_pos=read[::2, pos, j].mean().item(),
            read_neg=read[1::2, pos, j].mean().item(),
            rms=taken[:, j].square().mean().sqrt().item(),
            peak=taken[:, j].abs().max().item(),
            update=float(op.write.norm() * op.read.norm() * op.scale),
        )
        for label, coefs in [("local", local), ("all", all_steps)]:
            y = s[i]["head"].clone()
            change = op.scale * coefs[:, :, j, None] * op.write[None, None]
            y[:, dims] = (y[:, dims].float() + change).bfloat16()
            arms[key + "_" + label] = y
    scored = {}
    keys = list(arms)
    for offset in range(0, len(keys), 16):
        selected = keys[offset : offset + 16]
        y = from_heads(p, s, i, torch.stack([arms[key] for key in selected]))
        if not offset:
            assert torch.equal(y[0], p.original)
        scored.update({key: summary(a, p.original) for key, a in zip(selected, y)})
    return dict(scores=scored, survey=survey)


@torch.inference_mode()
def main():
    m = model_at()
    data = {}
    t = time.perf_counter()
    for tag in ELIG_DEV + OTHER:
        p = Replay(m, tag)
        s = stored(tag)
        r = {}
        for i, h, pos in LOCATION:
            entry = examine(m, p, s, i, h, pos)
            best = sorted(
                [(v["ok"], n) for n, v in entry["scores"].items()], reverse=True
            )
            print(tag, i, h, round(time.perf_counter() - t, 1), best[:2], flush=True)
            r[f"{i}.{h}"] = entry
        data[tag] = r
        save(OUT / "value-program.json", data)


if __name__ == "__main__":
    main()
