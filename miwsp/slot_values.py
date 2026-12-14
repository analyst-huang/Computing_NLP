"""Locate the exact earlier positions used by a name-transmitting head.

Rank offsets on construction prompts by the absolute size of the average
signed direct contribution of the donor-minus-recipient V. Hold attention
fixed. Then transplant values on *other* prompts and rerun all successors.
Two query heads can share V and yet have opposite effects.
"""

from time import perf_counter
from .common import model_at, OUT, torch, save
from .opaque import positions, MOVES
from .opaque_study import collect
from .slot_circuit import logits
from .values import prefill
from .routing import repeat_kv, att

LAYER = 21
HEADS = [1, 0, 13, 12]


def intervals(p, info):
    # Align offsets to the two arbitrary single-token labels. Mark
    # which of the two schema slots is the correct one in this recipient.
    r = torch.arange(p.n)
    index = (r & 1) ^ ((r >> 2) & 1)
    loc = torch.tensor([x["positions"]["names"] for x in info]).repeat_interleave(
        8, dim=0
    )
    token = torch.tensor([x["tokens"] for x in info]).repeat_interleave(8, dim=0)
    yes = loc[r, index]
    no = loc[r, index ^ 1]
    ids = p.inputs["input_ids"]
    assert torch.equal(ids[r, yes], token[r, r & 1]) and torch.equal(
        ids[r, no], token[r, (r & 1) ^ 1]
    )
    return yes, no


def data(p, s, info):
    q, k, v, mask = prefill(p, s, LAYER)
    j = torch.arange(p.n) ^ MOVES["names"]
    yes, no = intervals(p, info)
    K, V = k.clone(), v.clone()
    K[:, :, -1] = k[j, :, -1]
    V[:, :, -1] = v[j, :, -1]
    return q[j], K, V, v[j], mask, yes, no, j


def probability(q, k, mask):
    z = (q.float() @ repeat_kv(k, 2).float().transpose(-1, -2)) * 128 ** (-0.5)
    return z.masked_fill(~mask, -torch.inf).softmax(-1)[:, :, 0]


def direct(m, p, s, info):
    q, k, v, alt, mask, yes, no, j = data(p, s, info)
    prob = probability(q, k, mask)
    rms = (
        s[27]["post"].float().square().mean(-1) + m.model.norm.variance_epsilon
    ).rsqrt()
    W = m.lm_head.weight
    linear = (
        (W[p.want].float() - W[p.other].float())
        * m.model.norm.weight.float()
        * rms[:, None]
    )
    O = p.layers[LAYER].self_attn.o_proj.weight
    w = (linear @ O.float()).view(p.n, 16, 128)
    d = repeat_kv(alt.float() - v.float(), 2)
    dot = (d @ w.unsqueeze(-1)).squeeze(-1)
    vproj = dot * prob
    r = torch.arange(p.n)
    report = {}
    for h in HEADS:
        readings = {"all": float(vproj[:, h].sum(-1).mean())}
        for rel in range(-3, 40):

            def at(k):
                return float(k.mean())

            measurements = {}
            for name, idx in (("right", yes), ("other", no)):
                loc = idx + rel
                assert (loc < 0).all()
                measurements[name] = dict(
                    prob=at(prob[r, h, loc]),
                    difference=at(dot[r, h, loc]),
                    contribution=at(vproj[r, h, loc]),
                )
            measurements["sum"] = sum(
                row["contribution"] for row in measurements.values()
            )
            readings[rel] = measurements
        report[h] = readings
    return report


def intervention(p, s, info, selected):
    q, k, v, alt, mask, yes, no, j = data(p, s, info)
    before = att(q, k, v, mask)
    donor = s[LAYER]["head"][j]
    ys = {"before": before, "after": donor}
    r = torch.arange(p.n)
    for h in HEADS:

        def insert(name, a):
            y = before.clone()
            y[:, h] = a[:, h]
            ys[f"h{h}_" + name] = y

        top = selected[h][:3]
        insert("full_values", att(q, k, alt, mask))
        for label, offsets, which in (
            ("word", [0], "both"),
            ("after", [1], "both"),
            ("next", [2], "both"),
            ("best", top[:1], "both"),
            ("three", top, "both"),
            ("rest", top, "invert"),
            ("correct", top, "right"),
            ("foil", top, "other"),
            ("local", list(range(0, 9)), "both"),
        ):
            z = torch.zeros_like(mask).transpose(-1, -2)
            for off in offsets:
                if which != "other":
                    z[r, 0, yes + off, 0] = True
                if which != "right":
                    z[r, 0, no + off, 0] = True
            if which == "invert":
                z = ~z
            a = att(q, k, torch.where(z, alt, v), mask)
            insert(label, a)
    outcomes = {}
    measures = logits(p, s, LAYER, ys, j, outcomes)
    return dict(values=measures, raw=outcomes, full_identity=True)


@torch.inference_mode()
def main():
    m = model_at()
    start = perf_counter()
    source = {}
    for k in (0, 1):
        tag = f"opaque-source-{k}"
        p, s = collect(m, tag)
        source[tag] = direct(m, p, s, positions("source", k))
    ranked = {
        h: sorted(
            range(-3, 40),
            key=lambda j: abs(sum(row[h][j]["sum"] for row in source.values())),
            reverse=True,
        )
        for h in HEADS
    }
    save(OUT / "value-offsets-source.json", dict(data=source, order=ranked))
    print("source", [(h, x[:5]) for h, x in ranked.items()], flush=True)
    for k in (0, 1):
        tag = f"opaque-dev-{k}"
        p, s = collect(m, tag)
        info = positions("dev", k)
        row = direct(m, p, s, info)
        r = intervention(p, s, info, ranked)
        save(OUT / f"value-offsets-dev-{k}.json", dict(direct=row, order=ranked, **r))
        print(
            tag,
            [(q, v["correct"]) for q, v in r["values"].items() if q.startswith("h1_")],
            round(perf_counter() - start, 1),
            flush=True,
        )


if __name__ == "__main__":
    main()
