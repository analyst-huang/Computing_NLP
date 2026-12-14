"""Causal checks connecting a physical writer to an installed two-cell edit.

The sender's direction is the contraction of the ACTUAL W_O columns with
the installed gate rows and the receiver RMSNorm weights. The direction
is predeclared algebraically. Verify against controlled interventions on a
different set of services. Recompute norms, BF16 operations and downstream
competition for the interventions. Never use a BFCL example here.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import model_at, OUT, torch, save
from .initial import ELIG, MORE, ELIG_DEV, OTHER
from .free import program
from .weights import variant
from .directions import stored
from .replay import Replay, alt_rows
from .scan import contrast
from .screen import summary


def sites(ops):
    assert {w.op for w in ops} == {"gate", "up", "down"} and len(ops) == 6
    (i,) = {w.layer for w in ops}
    c = [w.row for w in ops if w.op == "gate"]
    assert len(c) == 2 and c[0] != c[1]
    return i, c


def gate_row(m, i, c):
    b = m.model.layers[i]
    k = b.mlp.gate_proj.weight[c].float().mean(0)
    # Counterfactuals below explicitly carry BOTH installed up rows.
    # FP32 cancellation in the requested delta can perturb one BF16 entry.
    a, b2 = b.mlp.up_proj.weight[c].float().unbind(0)
    assert (a - b2).norm() < 1e-4 * a.norm()
    return k * b.post_attention_layernorm.weight.float()


def path_vector(m, j, h, d):
    W = m.model.layers[j].self_attn.o_proj.weight[:, h * 128 : (h + 1) * 128].float()
    return W.T @ d


def rank(m, i, c):
    d = gate_row(m, i, c)
    rows = [stored(t) for t in ELIG + MORE]
    b = m.model.layers[i]

    def cat(j, key):
        return torch.cat([s[j][key] for s in rows]).float()

    r = cat(i, "mid")
    scale = (r.square().mean(1) + b.post_attention_layernorm.variance_epsilon).rsqrt()

    def signed(values):
        return (values[1::2] - values[::2]).mean(0)

    expected = float(signed((r @ d) * scale))
    real = float(
        signed(b.mlp.gate_proj(cat(i, "ln2").bfloat16())[:, c].float().mean(-1))
    )
    heads = {}
    blocks = {}
    for j in range(i + 1):
        W = m.model.layers[j].self_attn.o_proj.weight.float()
        signal = (cat(j, "head") * (d @ W).reshape(16, 128)).sum(-1)
        contributions = signed(signal * scale[:, None])
        for h, v in enumerate(contributions):
            heads[f"{j}.{h}"] = float(v)
        if j < i:
            blocks[f"{j}.M"] = float(signed((cat(j, "mlp") @ d) * scale))

    def ordered(x):
        return sorted(x.items(), key=lambda p: -p[1])

    total = sum(heads.values()) + sum(blocks.values())
    a, b2 = b.mlp.up_proj.weight[c].float().unbind(0)
    return dict(
        up_differences=int((a != b2).sum()),
        up_relative=float((a - b2).norm() / a.norm()),
        conditions=ELIG + MORE,
        gate_gap=real,
        continuous=expected,
        heads=ordered(heads),
        blocks=ordered(blocks),
        remainder=real - total,
        embedding=float(signed((cat(0, "pre") @ d) * scale)),
    )


def transmitted(x, axis):
    """Whole edit, component parallel to the new read, remainder, equal-norm off axis."""
    u = axis / axis.norm()
    v = u.roll(37)
    v = v - u * (u @ v)
    v = v / v.norm()
    assert abs(float(v @ u)) < 1e-5
    diff = alt_rows(x).float() - x.float()
    amp = diff @ u
    part = amp[:, None] * u
    neutral = amp[:, None] * v
    assert torch.allclose(neutral.norm(dim=1), part.norm(dim=1), rtol=1e-4, atol=1e-6)
    return dict(
        whole=alt_rows(x),
        parallel=(x.float() + part).to(x),
        rest=(x.float() + diff - part).to(x),
        rotated=(x.float() + neutral).to(x),
        identity=x,
        service=x.roll(4, dims=0),
    )


def broadcast(m, s, j, h, d):
    out = transmitted(s[j]["head"][:, h], path_vector(m, j, h, d))
    b = m.model.layers[j].self_attn
    base = s[j]["head"]
    arms = base[None].repeat(len(out), 1, 1, 1)
    arms[:, :, h] = torch.stack(list(out.values()))
    y = b.o_proj(arms.flatten(-2))
    assert torch.equal(y[list(out).index("identity")], s[j]["att"])
    return {k: v for k, v in zip(out, y)}


def pairs(z, base, reference, p):
    r = summary(z, base)
    effect = contrast(p, z, reference, "swap")
    r.update(fixed=effect["fixed"], dynamic=effect["dynamic"], flips=effect["switched"])
    return r


def direct(m, p, i, c, senders, d):
    s = stored(p.tag)
    b = m.model.layers[i]
    ref = s[i]["mid"]
    mids = {"identity": ref, "swap_all": alt_rows(ref), "service": ref.roll(4, dims=0)}
    for j, h in senders:
        for k, y in broadcast(m, s, j, h, d).items():
            if k == "identity":
                continue
            alt = ref.float() + y.float() - s[j]["att"].float()
            mids[f"{j}.{h}_{k}"] = alt.to(ref)
    ln = b.post_attention_layernorm(torch.stack(list(mids.values())))
    g = b.mlp.gate_proj(ln)[:, :, c]
    up = b.mlp.up_proj(ln)[:, :, c]
    values = {"base": (g[0], up[0])}
    for idx, key in enumerate(mids):
        values[key] = (g[idx], up[idx])
    # The common gate component carries the association, the difference
    # controls the translated gate spacing. Exchange them separately.
    shared = g.float().mean(-1, keepdim=True)
    spacing = g.float() - shared
    values["association"] = ((shared[1] + spacing[0]).to(g), up[0])
    values["position"] = ((shared[0] + spacing[1]).to(g), up[1])
    values["up_only"] = (g[0], up[1])
    values["gate_only"] = (g[1], up[0])
    values["mute"] = (g[0], torch.zeros_like(up[0]))
    values["restore"] = values["base"]
    before = p.run(start=i, x=s[i]["pre"][None])
    names = list(values)
    output = {}
    for start in range(0, len(names), 9):
        sub = names[start : start + 9]
        gv, uv = [torch.stack(buf) for buf in zip(*(values[k] for k in sub))]

        def action(layer, key, x):
            if layer != i or key not in ("gate", "up", "mlp"):
                return x
            x = x.clone()
            if key == "gate":
                x[:, :, c] = gv
            elif key == "up":
                x[:, :, c] = uv
            else:
                for j, name in enumerate(sub):
                    if name in ("base", "restore"):
                        x[j] = s[i]["mlp"]
            return x

        result = p.run(action, start=i, x=s[i]["pre"][None].expand(len(sub), -1, -1))
        for name, y in zip(sub, result):
            if name == "identity":
                assert torch.equal(y, before[0])
            if name in ("base", "restore"):
                assert torch.equal(y, p.reference)
        for name, y in zip(sub, p.stats(result)):
            output[name] = y
    records = {}
    for j, (k, y) in enumerate(output.items()):
        records[k] = pairs(y, p.original, output["identity"], p)
        gv = values[k][0].float().mean(-1)
        records[k].update(gap=float((gv[1::2] - gv[::2]).mean()))
    return records


def full(m, p, j, h, d, i, c, edited):
    s = stored(p.tag)
    v = transmitted(s[j]["head"][:, h], path_vector(m, j, h, d))
    labels = list(v)
    if edited:
        labels += ["clamp_rows", "clamp_association"]
    b = m.model.layers[i]
    baseline = {
        key: getattr(b.mlp, key + "_proj")(s[i]["ln2"])[:, c] for key in ("gate", "up")
    }

    def replace(layer, key, x):
        if layer == j and key == "head":
            x = x.clone()
            x[:, :, h] = torch.stack([v.get(k, v["whole"]) for k in labels])
        if edited and layer == i and key in ("gate", "up"):
            x = x.clone()
            x[-2, :, c] = baseline[key]
            if key == "gate":
                z = x[-1, :, c].float()
                x[-1, :, c] = (
                    z
                    - z.mean(-1, keepdim=True)
                    + baseline[key].float().mean(-1, keepdim=True)
                ).to(x)
        return x

    inp = s[j]["pre"][None].expand(len(labels), -1, -1)
    result = p.run(replace, start=j, x=inp)
    reference = p.run(start=i, x=s[i]["pre"][None])[0] if edited else p.reference
    assert torch.equal(result[labels.index("identity")], reference)
    data = p.stats(result)
    base = data[labels.index("identity")]
    return {key: pairs(y, p.original, base, p) for key, y in zip(labels, data)}


@torch.inference_mode()
def run(m, name, tags):
    ops = program(m, name)
    i, c = sites(ops)
    t = perf_counter()
    with variant(m, ops):
        d = gate_row(m, i, c)
        ranking = rank(m, i, c)
    rec = dict(name=name, layer=i, cells=c, rank=ranking, tests={})
    print(name, "top", ranking["heads"][:4], flush=True)
    top = tuple(map(int, ranking["heads"][0][0].split(".")))
    senders = list(
        dict.fromkeys(
            [top, (top[0], top[1] ^ 1), (17, 1), (17, 0), (15, 9), (15, 8), (18, 11)]
        )
    )
    senders = [h for h in senders if h[0] <= i]
    for tag in tags:
        p = Replay(m, tag)
        base = full(m, p, *top, d, i, c, False)
        with variant(m, ops):
            edited = full(m, p, *top, d, i, c, True)
            isolated = direct(m, p, i, c, senders, d)
        rec["tests"][tag] = dict(base=base, edited=edited, direct=isolated)
        save(OUT / ("read-link-" + name + ".json"), rec)
        print(
            tag,
            round(perf_counter() - t, 1),
            [
                isolated[k]["ok"]
                for k in (
                    "base",
                    "identity",
                    "swap_all",
                    "association",
                    "position",
                    "mute",
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--tags", nargs="+", default=ELIG_DEV + OTHER)
    a = ap.parse_args()
    m = model_at()
    for name in a.names:
        run(m, name, a.tags)
