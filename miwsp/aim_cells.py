"""Disaggregate the dominant MLP senders into SwiGLU coordinates.

Interchange selected activations with the matching preface trajectory,
propagating their write through the final-position direct edge to the
four Q21 reads only. Hold all indirect edges and K/V fixed. Compare
gate-only and up-only interventions and controls in both directions.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import OUT, torch, save, model_at
from .aim_causal import load, pre_q, L, PAIR, tags, rotated, insert, score, brief
from .replay import Replay
from .naming import extend

BLOCKS = [17, 18, 19, 20]
D = 6144


def parts(m, banks):
    result = []
    for i in BLOCKS:
        layer = m.model.layers[i]
        pre = torch.stack([z[i]["pre"] for z in banks])
        hs = torch.stack([z[i]["head"] for z in banks])
        mid = pre + layer.self_attn.o_proj(hs.flatten(2))
        x = layer.post_attention_layernorm(mid)
        b = layer.mlp
        g = b.act_fn(b.gate_proj(x))
        u = b.up_proj(x)
        z = g * u
        assert z.size(-1) == D
        assert torch.equal(
            mid + b.down_proj(z), torch.stack([a[i]["post"] for a in banks])
        )
        result.append((g, u, z))
    return [torch.cat(t, dim=-1) for t in zip(*result)]


def matrix(m):
    return torch.cat(
        [m.model.layers[i].mlp.down_proj.weight.T.float() for i in BLOCKS], 0
    )


def read(m, a, b):
    layer = m.model.layers[L]
    denom = (
        b.float().square().mean(-1) + layer.input_layernorm.variance_epsilon
    ).sqrt()
    w = (
        layer.self_attn.q_proj.weight.float()
        .view(16, 128, 2048)[list(PAIR)]
        .flatten(0, 1)
    )
    v = pre_q(m, b, PAIR) - pre_q(m, a, PAIR)
    return (
        (v @ w) * layer.input_layernorm.weight.float()[None] / denom[:, None]
    ) / v.square().sum(-1, keepdim=True).clamp_min(1e-6)


def report(m, bank):
    out = {}
    for tag in tags("source"):
        d = load("aim-" + tag)["states"]
        keys = ("empty", "opposite", "match")
        g, u, z = parts(m, [d[k] for k in keys])
        for j, k in enumerate(keys[:2]):
            x = d[k][L]["pre"]
            y = d["match"][L]["pre"]
            inc = z[2].float() - z[j].float()
            effect = inc * (read(m, x, y) @ bank.T)
            out.setdefault(k, []).append(effect)
    records = {}
    for k, items in out.items():
        x = torch.cat(items)
        mean = x.mean(0)
        order = mean.argsort(descending=True)
        view = {}
        for n in (1, 4, 16, 64, 256, 1024):
            ix = order[:n]
            view[n] = dict(
                positive=float(mean[ix].sum()),
                negative=float(mean[order[-n:]].sum()),
                per_block=[int((ix // D == j).sum()) for j in range(4)],
            )

        def axes(idx):
            return [
                dict(
                    layer=BLOCKS[j // D],
                    unit=int(j % D),
                    mean=float(mean[j]),
                    positive=int((x[:, j] > 0).sum()),
                    by_style=[float(t[:, j].mean()) for t in items],
                )
                for j in idx.tolist()
            ]

        records[k] = dict(
            n=len(x),
            total=float(mean.sum()),
            cuts=view,
            top=axes(order[:256]),
            bottom=axes(order[-64:]),
            order=order.tolist(),
        )
    return records


def groups(r, key):
    o = r[key]["order"]
    alt = r["empty" if key == "opposite" else "opposite"]["order"]
    gen = torch.Generator().manual_seed(184629)
    q = {f"top{n}": o[:n] for n in (1, 4, 16, 64, 256, 1024)}
    q.update(
        low64=o[-64:],
        random64=torch.randperm(len(o), generator=gen).tolist()[:64],
        alternate64=alt[:64],
    )
    q.update(gate64=o[:64], up64=o[:64], gate256=o[:256], up256=o[:256])
    return q


def difference(g, u, z, j, idx, mode):
    a = z[j, :, idx].float()
    if mode.startswith("gate"):
        b = g[1 - j, :, idx] * u[j, :, idx]
    elif mode.startswith("up"):
        b = g[j, :, idx] * u[1 - j, :, idx]
    else:
        b = z[1 - j, :, idx]
    return b.float() - a


def test(m, bank, r, style, key):
    tag = f"cube-dev-{style}"
    d = load("aim-" + tag)["states"]
    a, b = d[key], d["match"]
    traj = Replay(m, tag)
    p, s = extend(m, traj, "" if key == "empty" else "change")
    del traj
    assert torch.equal(s[L]["pre"], a[L]["pre"])
    p.actual = score(p, p.reference[None])[0]
    x0, x1 = a[L]["pre"], b[L]["pre"]
    g, u, z = parts(m, [a, b])
    view = groups(r, key)
    data = {}
    for mode, j in (("insert", 0), ("recover", 1)):
        ref = x0 if j == 0 else x1
        tests = {"baseline": x0, "target": x1}
        for tag1, idx in view.items():
            c = difference(g, u, z, j, idx, tag1)
            shifted = (ref.float() + c @ bank[idx]).to(ref)
            tests[mode + "_" + tag1] = shifted
        full = ref.float() + (z[1 - j].float() - z[j].float()) @ bank
        tests[mode + "_all"] = full.to(ref)
        keys = list(tests)
        for start in range(0, len(keys), 5):
            group = keys[start : start + 5]
            x = torch.stack([tests[k] for k in group])
            qs = torch.stack([rotated(p, w, L) for w in x])
            y = insert(p, x0, x, qs)
            if not start:
                assert torch.equal(y[0], p.reference)
                if j == 0:
                    target = y[1].clone()
                else:
                    assert torch.equal(y[1], target)
            obs = score(p, y)
            for k, row in zip(group, obs):
                data[k] = dict(summary=brief(p, row), responses=row.tolist())
            del y
    return dict(identity=True, rows=data, control=key, n=p.n)


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("controls", nargs="+", choices=("empty", "opposite"))
    a = ap.parse_args()
    m = model_at()
    w = matrix(m)
    start = perf_counter()
    result = report(m, w)
    save(OUT / "aim-unit-source.json", result)
    for k, v in result.items():
        print(
            k,
            round(v["total"], 4),
            [(n, round(y["positive"], 4)) for n, y in v["cuts"].items()],
            [(r["layer"], r["unit"]) for r in v["top"][:6]],
            flush=True,
        )
    for key in a.controls:
        for style in (2, 3, 1, 0):
            rec = test(m, w, result, style, key)
            save(OUT / f"aim-unit-{key}-{style}.json", rec)
            print(
                key,
                style,
                [v["summary"]["correct"] for v in rec["rows"].values()],
                round(perf_counter() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
