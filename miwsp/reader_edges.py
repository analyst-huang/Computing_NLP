"""Force a change through only the two new cells' read of selected senders.

For one sender set, change those head outputs before O, add the difference
between rounded attention outputs to the unmodified input of the reader,
and re-evaluate RMSNorm and the two rows. Other paths stay fixed. Only one
sign variable is allowed through. All blocks after this MLP run normally.
"""

import time, json
from .common import torch, model_at, OUT, save
from .writers import I, build
from .weights import variant
from .round8 import quiet
from .directions import stored
from .logic import TEST, POLARITY
from .screen import summary
from .replay import Replay


def choices(axis):
    source = json.loads((OUT / "writers-source.json").read_text())["reads"][axis]
    rank = [k for k, v in source["heads"]]
    mlp = [k for k, v in source["blocks"]]

    def twins(seq):
        return [f"{u}.{int(h)^1}" for u, h in (v.split(".") for v in seq)]

    selected = {
        "top1": rank[:1],
        "other": rank[1:2],
        "top3": rank[:3],
        "top5": rank[:5],
        "top10": rank[:10],
        "counter": rank[-5:],
        "sibling": twins(rank[:1]),
        "siblings": twins(rank[:5]),
        "mlp": mlp[:1],
        "mlps": mlp[:2],
        "mix": rank[:3] + mlp[:2],
        "mix10": rank[:10] + mlp[:2],
        "mix16": rank[:16] + mlp[:3],
        "shared": ["17.1", "17.12", "16.4", "16.8", "16.M", "15.M"],
        "late": [k for k in rank if k.split(".")[0] == "17"],
    }
    for k in ("17.12", "16.8", "16.4", "15.9", "17.0", "17.13"):
        selected["at" + k] = [k]
    return selected


def origin(s):
    return s[I]["mid"]


def changes(model, s, d, donor, settings):
    ref = origin(s)
    buf = ref[None].float().repeat(len(settings), 1, 1)
    groups = {}
    for k, senders in enumerate(settings.values()):
        for path in senders:
            i, h = path.split(".")
            i = int(i)
            if h == "M":
                assert i < I
                buf[k] += d[i]["mlp"][donor].float() - s[i]["mlp"].float()
            else:
                groups.setdefault(i, {}).setdefault(k, []).append(int(h))
    for i, rows in groups.items():
        keys = list(rows)
        a = s[i]["head"]
        v = a[None].repeat(len(rows) + 1, 1, 1, 1)
        u = d[i]["head"][donor]
        for j, heads in enumerate(rows.values()):
            v[j, :, heads] = u[:, heads]
        r = model.model.layers[i].self_attn.o_proj(v.flatten(-2))
        assert torch.equal(r[-1], s[i]["att"])
        buf[keys] += r[:-1].float() - s[i]["att"].float()
    return torch.cat((ref[None], origin(d)[donor][None], buf.to(ref)))


def direct(m, p, index, axis, sets):
    b = m.model.layers[I]
    tag = TEST[index]
    s = stored(tag)
    d = stored(TEST[index ^ 1]) if axis == "P" else s
    n = len(s[I]["mid"])
    ix = torch.arange(n)
    donor = ix ^ 1
    orig = ["base", "edit", "whole_read"]
    labels = orig + list(sets)
    alt = changes(m, s, d, donor, sets)
    h = b.post_attention_layernorm(alt)
    c = quiet(I)
    g = b.mlp.gate_proj(h)[:, :, c]
    u = b.mlp.up_proj(h)[:, :, c]
    polarity = torch.full((n,), float(POLARITY[index]))
    eq = polarity * (1 - 2 * ix.remainder(2))
    target = eq if axis == "E" else polarity

    def change(layer, site, x):
        if layer != I:
            return x
        if site == "mlp":
            x = x.clone()
            x[0] = s[I]["mlp"]
        if axis == "E" and site == "up":
            x = x.clone()
            assert torch.equal(x[1, :, c], u[0])
            x[1:, :, c] = u
        if axis == "P" and site == "gate":
            x = x.clone()
            assert torch.equal(x[1, :, c], g[0])
            v = g.float()
            common = v[0].mean(-1)
            diff = (v[:, :, 0] - v[:, :, 1]) / 2
            y = torch.stack([common + diff, common - diff], -1).to(x)
            assert torch.equal(y[0], g[0])
            x[1:, :, c] = y
        return x

    logits = p.run(change, start=I, x=s[I]["pre"][None].expand(len(labels), -1, -1))
    assert torch.equal(logits[0], p.reference)
    values = p.stats(logits)
    reading = (
        u[:, :, 0].float()
        if axis == "E"
        else (g[:, :, 0].float() - g[:, :, 1].float()) / 2
    )
    delta = (reading - reading[0]) * target
    result = {}
    for j, (k, z) in enumerate(zip(labels, values)):
        r = summary(z, p.original)
        r.update(
            changed_vs_edit=int(z[:, 2].ne(values[1, :, 2]).sum()),
            flip_toward_donor=int(((z[:, 2] > 0) != (ix % 2 == 0)).sum()),
            logit_shift_vs_edit=float(
                ((z[:, 0] - values[1, :, 0]) * (1 - 2 * ix.remainder(2))).mean()
            ),
        )
        if j:
            r.update(
                read_correct=int((reading[j - 1] * target > 0).sum()),
                signed_mean=float((reading[j - 1] * target).mean()),
                normalized_delta=float(delta[j - 1].mean() / delta[1].mean()),
            )
        result[k] = r
    return result


@torch.inference_mode()
def main():
    m = model_at()
    recipe = build(m)
    sets = {k: choices(k) for k in ("E", "P")}
    data = {"program": "round8i17b512bguardx4", "senders": sets, "panels": {}}
    start = time.perf_counter()
    with variant(m, recipe):
        for index, tag in enumerate(TEST):
            p = Replay(m, tag)
            report = {
                axis: direct(m, p, index, axis, sets[axis]) for axis in ("E", "P")
            }
            data["panels"][tag] = report
            for key, r in report.items():
                print(
                    tag,
                    key,
                    round(time.perf_counter() - start, 1),
                    [
                        (j, r[j]["ok"])
                        for j in (
                            "edit",
                            "whole_read",
                            "top1",
                            "top5",
                            "siblings",
                            "mix10",
                        )
                    ],
                    flush=True,
                )
            save(OUT / "reader-edges.json", data)


if __name__ == "__main__":
    main()
