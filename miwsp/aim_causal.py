"""Trace the preface-dependent displacement through selected Q21 rows.

At each upstream layer split delta residual into 16 attention writes
(physical FP32 projection of BF16 head differences) and the installed
MLP output. Track all rounding remainders. Rank on synthetic source
domains by projection onto the *pre-q_norm* matched change. Test by
inserting and restoring only that subset for the 4 downstream reads;
the rest of the model, cache and final-position residual remain fixed.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import model_at, OUT, save, torch
from .replay import Replay
from .naming import extend
from .name_transfer import rotated, score
from .opaque_study import brief
from .aim_edit import load, L, PAIR
from .cube_read import tags

WIDTH = 17
LABELS = [
    str(i) + "." + ("mlp" if j == 16 else str(j))
    for i in range(L)
    for j in range(WIDTH)
] + ["roundoff"]


def pre_q(m, x, idx):
    layer = m.model.layers[L]
    v = (
        layer.self_attn.q_proj(layer.input_layernorm(x))
        .float()
        .reshape(len(x), 16, 128)
    )
    return v[:, list(idx)].flatten(1)


def decompose(m, a, b):
    rows = []
    for i in range(L):
        layer = m.model.layers[i]
        # Recompute and require the full original and donor blocks.
        pre = torch.cat([z[i]["pre"] for z in (a, b)])
        hp = torch.cat([z[i]["head"] for z in (a, b)])
        mid = pre + layer.self_attn.o_proj(hp.flatten(1))
        mlp = layer.mlp(layer.post_attention_layernorm(mid))
        assert torch.equal(mid + mlp, torch.cat([z[i]["post"] for z in (a, b)]))
        dx = b[i]["head"].float() - a[i]["head"].float()
        wo = layer.self_attn.o_proj.weight.float().view(2048, 16, 128).permute(1, 2, 0)
        head = torch.bmm(dx.transpose(0, 1), wo)
        u, v = mlp.float().chunk(2)
        rows += [head, (v - u)[None]]
    x = torch.cat(rows).double()
    delta = b[L]["pre"].double() - a[L]["pre"].double()
    assert torch.equal(a[0]["pre"], b[0]["pre"])
    eps = delta - x.sum(0)
    all_writes = torch.cat([x, eps[None]])
    assert len(all_writes) == len(LABELS)
    assert (all_writes.sum(0) - delta).abs().max() < 1e-10
    return all_writes


def components(m, dx, a, b, idx):
    # Use donor RMS in the numerator term, leaving the change in the
    # denominator and low-precision effects unassigned.
    layer = m.model.layers[L]
    rms = (b.float().square().mean(-1) + layer.input_layernorm.variance_epsilon).sqrt()
    w = (
        layer.self_attn.q_proj.weight.float()
        .view(16, 128, 2048)[list(idx)]
        .flatten(0, 1)
    )
    delta = pre_q(m, b, idx) - pre_q(m, a, idx)
    axis = (delta @ w) * layer.input_layernorm.weight.float()[None] / rms[:, None]
    c = (dx * axis[None]).sum(-1)
    denom = delta.square().sum(-1)
    weights = c / denom[None].clamp_min(1e-6)
    return weights.mean(1), 1.0 - weights.sum(0).mean()


def rank(m, baseline):
    names = {
        "main": PAIR,
        "positive": (1, 13),
        "one": (1,),
        "sibling": (0,),
        "other": tuple(j for j in range(16) if j not in PAIR),
    }
    totals = {k: [] for k in names}
    stats = {}
    for tag in tags("source"):
        s = load("aim-" + tag)["states"]
        a, b = s[baseline], s["match"]
        writes = decompose(m, a, b)
        stats[tag] = {}
        for k, idx in names.items():
            vals, rem = components(m, writes, a[L]["pre"], b[L]["pre"], idx)
            totals[k].append(vals)
            stats[tag][k] = dict(weights=vals.tolist(), denominator=float(rem))
        del writes
    report = {}
    for k, v in totals.items():
        z = torch.stack(v).mean(0)
        order = z[:-1].argsort(descending=True).tolist()
        report[k] = dict(
            order=order, channels=[LABELS[j] for j in order], weights=z.tolist()
        )
    return dict(labels=LABELS, summary=report, per_tag=stats)


def masks(result):
    n = len(LABELS)
    sets = {"all": list(range(n)), "zero": []}
    main = result["summary"]["main"]["order"]
    sets.update(
        heads=[j for j in range(n - 1) if j % WIDTH != 16],
        mlps=list(range(16, n - 1, WIDTH)),
    )
    for k in [1, 4, 16, 64]:
        sets["top" + str(k)] = main[:k]
    gen = torch.Generator().manual_seed(114557)
    sets["random16"] = torch.randperm(n - 1, generator=gen)[:16].tolist()
    sets["low16"] = main[-16:]
    for k, t in result["summary"].items():
        if k != "main":
            sets["top16" + k] = t["order"][:16]
    return sets


def insert(p, old, y, channel):
    def change(i, site, x):
        if i == L and site == "q":
            x = x.clone()
            x[:, :, list(PAIR)] = channel[:, :, list(PAIR)]
        return x

    return p.run(fn=change, start=L, x=old[None].expand(len(y), -1, -1))


def run(m, style, baseline, result):
    tag = f"cube-dev-{style}"
    s = load("aim-" + tag)["states"]
    a, b = s[baseline], s["match"]
    # The recipient is a history with no instruction-bearing preamble in
    # the empty arm. In the second experiment the preamble is misleading.
    track = Replay(m, tag)
    p, c = extend(m, track, "" if baseline == "empty" else "change")
    del track
    assert torch.equal(a[L]["pre"], c[L]["pre"])
    assert torch.equal(a[L]["q"], c[L]["q"])
    p.actual = score(p, p.reference[None])[0]
    writes = decompose(m, a, b)
    x0, x1 = a[L]["pre"], b[L]["pre"]
    sets = masks(result)
    results = {}
    samples = {}
    for mode in ("insert", "recover"):
        keys = list(sets)
        for start in range(0, len(keys), 5):
            group = keys[start : start + 5]
            ds = torch.stack([writes[sets[k]].sum(0) for k in group])
            x = (
                x0.double()[None] + ds if mode == "insert" else x1.double()[None] - ds
            ).to(x0)
            if not start:
                assert torch.equal(x[0], x1 if mode == "insert" else x0)
                assert torch.equal(x[1], x0 if mode == "insert" else x1)
            q = torch.stack([rotated(p, row, L) for row in x])
            y = insert(p, x0, x, q)
            if not start:
                assert torch.equal(y[int(mode == "insert")], p.reference)
                u = int(mode == "recover")
                if mode == "insert":
                    full = y[u].clone()
                else:
                    assert torch.equal(y[u], full)
            observed = score(p, y)
            for key, obs in zip(group, observed):
                k = mode + "_" + key
                results[k] = brief(p, obs)
                samples[k] = obs.tolist()
            del y
    return dict(
        n=p.n,
        control=baseline,
        identity=True,
        summary=results,
        values=samples,
        selected=sets,
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("control", choices=["empty", "opposite"])
    args = ap.parse_args()
    m = model_at()
    start = perf_counter()
    table = rank(m, args.control)
    save(OUT / f"aim-senders-{args.control}.json", table)
    main = table["summary"]["main"]
    print(
        "top16",
        [
            (k, round(main["weights"][j], 3))
            for k, j in zip(main["channels"][:16], main["order"])
        ],
        round(perf_counter() - start, 1),
        flush=True,
    )
    for style in (2, 3, 1, 0):
        r = run(m, style, args.control, table)
        save(OUT / f"aim-edge-{args.control}-{style}.json", r)
        print(
            style,
            [v["correct"] for v in r["summary"].values()],
            round(perf_counter() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
