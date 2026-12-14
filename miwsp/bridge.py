"""Path isolation, blocking and restoration under a fixed prefix."""

from argparse import ArgumentParser
import time
import torch.nn.functional as F
from .edges import get_kv, query
from .routing import from_heads
from .common import torch, model_at, OUT, save
from .replay import Replay, alt_rows
from .scan import contrast, states

BRIDGES = [
    (16, 4, 17, 1),
    (19, "M", 21, 12),
    (21, 12, 24, 6),
    (21, 13, 24, 6),
    (21, 12, 24, 7),
]


def profile(p, scores):
    r = contrast(p, scores, p.original, "swap")
    r["margin_means"] = (
        scores[0::2, :2].mean(0).tolist() + scores[1::2, :2].mean(0).tolist()
    )
    return r


def intervention(p, ref, bridge):
    a, h, b, g = bridge
    assert a < b
    x = ref[a]["pre"]

    def send(i, site, t):
        if i == a and h == "M" and site == "mlp":
            return alt_rows(t, 1)
        elif i == a and site == "head" and isinstance(h, int):
            t = t.clone()
            t[:, :, h] = alt_rows(ref[a]["head"][:, h])
        return t

    # A single common run up to the receiving layer.
    through = p.run(send, start=a, x=x[None], stop=b, hidden=True)[0]
    if h == "M":
        delta = alt_rows(ref[a]["mlp"]).float() - ref[a]["mlp"].float()
    else:
        m = ref[a]["head"].clone()
        m[:, h] = alt_rows(m[:, h])
        delta = (
            p.layers[a].self_attn.o_proj(m.flatten(1)).float() - ref[a]["att"].float()
        )
    base = ref[b]["pre"]
    direct = (base.float() + delta).to(base)
    Q = query(p, b, g, torch.stack([base, through, direct]))
    assert torch.equal(Q[0], ref[b]["q"][:, g])
    shots = [
        "self",
        "sender",
        "blockQ",
        "blockHead",
        "throughQ",
        "directQ",
        "muteReceiver",
        "muteSenderAndReceiver",
        "repairReceiver",
        "reverseQ",
    ]

    def route(i, site, t):
        if i != b:
            return t
        if site == "q":
            t = t.clone()
            t[2, :, g] = Q[0]
            t[4, :, g] = Q[1]
            t[5, :, g] = Q[2]
            t[9, :, g] = alt_rows(Q[0])
        if site == "head":
            t = t.clone()
            t[3, :, g] = ref[b]["head"][:, g]
            t[6:9, :, g] = 0
            # Restore a head knocked out on the sender intervention with
            # its matched counterfactual value from the same forward pass.
            t[8, :, g] = t[1, :, g]
        return t

    z = p.run(
        route,
        start=b,
        x=torch.stack(
            [base, through, through, through, base, base, base, through, through, base]
        ),
    )
    assert torch.equal(z[0], p.reference) and torch.equal(z[1], z[8])
    out = {k: profile(p, r) for k, r in zip(shots, p.stats(z))}
    return out


def tokens(p, ref, i=24, h=6):
    s = ref[i]
    ids = p.inputs["input_ids"]
    k, v, mask = get_kv(p, i, h, s)
    mask = mask[:, 0, 0]
    rows = torch.arange(len(ids))
    loc = (ids == 151657).nonzero()[:, 1].view(len(ids), 3)
    assert all((ids[rows, col] == 151657).all() for col in loc.T)
    q = s["q"][:, h]
    locations = {
        "definition": loc[:, 0],
        "example": loc[:, 1],
        "prior": loc[:, 2],
        "pre_prior": loc[:, 2] - 1,
        "post_prior": loc[:, 2] + 1,
        "last": loc[:, 2].new_full((len(ids),), ids.size(1) - 1),
    }
    base_prob = (
        (q[:, None].float() @ k.float().transpose(-1, -2)) * (128**-0.5)
    ).squeeze(1)
    base_prob = base_prob.masked_fill(~mask, -torch.inf).softmax(-1)
    ar = {}

    def evaluate(name, changed, vs):
        altmask = mask & ~changed
        for label, query_v in (("normal", q), ("swap", alt_rows(q))):
            result = F.scaled_dot_product_attention(
                query_v[:, None, None].contiguous(),
                k[:, None],
                vs[:, None],
                attn_mask=altmask[:, None, None],
                scale=128**-0.5,
            )[:, 0, 0]
            ar[name + "_" + label] = result

    zero = torch.zeros_like(mask)
    evaluate("all", zero, v)
    assert torch.equal(ar["all_normal"], s["head"][:, h])
    to_ablate = {
        name: torch.zeros_like(mask).scatter_(1, l[:, None], True)
        for name, l in locations.items()
    }
    to_ablate["both_system"] = to_ablate["definition"] | to_ablate["example"]
    to_ablate["all_tags"] = ids == 151657
    stats = {}
    for name, idx in to_ablate.items():
        mass = (base_prob * idx).sum(1)
        stats[name] = [float(mass[::2].mean()), float(mass[1::2].mean())]
        evaluate("omit_" + name, idx, v)
        evaluate("zeroV_" + name, zero, v.masked_fill(idx[:, :, None], 0))
    # Delete all copies, restore just one role, compare with equally many
    # neighboring tokens deleted. Attention renormalizes only in omission arms.
    for name in ("definition", "example", "prior", "both_system"):
        evaluate("restore_" + name, to_ablate["all_tags"] & ~to_ablate[name], v)
    # Keep key scores constant and compare an exact restoration of the
    # definition value with a restoration of the same role by another tag.
    for name in ("definition", "example", "prior", "both_system"):
        cut = to_ablate["all_tags"] & ~to_ablate[name]
        evaluate("recoverV_" + name, zero, v.masked_fill(cut[:, :, None], 0))
    excluded = base_prob.masked_fill(to_ablate["definition"], 0)
    prob_after = excluded / excluded.sum(-1, keepdim=True).clamp_min(1e-15)
    redistributed = {}
    for name, idx in to_ablate.items():
        a = (prob_after * idx).sum(-1)
        redistributed[name] = [float(a[::2].mean()), float(a[1::2].mean())]
    for key, dst in (
        ("example", "prior"),
        ("prior", "example"),
        ("example", "definition"),
        ("prior", "definition"),
        ("pre_prior", "definition"),
    ):
        vv = v.clone()
        vv[rows, locations[dst]] = v[rows, locations[key]]
        evaluate(f"value_{key}_into_{dst}", zero, vv)
    effects = {}
    arms = list(ar)
    out = {}
    for begin in range(0, len(ar), 12):
        keys = arms[begin : begin + 12]
        heads = s["head"][None].repeat(len(keys), 1, 1, 1)
        heads[:, :, h, :] = torch.stack([ar[k] for k in keys])
        r = from_heads(p, ref, i, heads)
        out.update(dict(zip(keys, r)))
    for name in [k.removesuffix("_normal") for k in ar if k.endswith("_normal")]:
        before, after = out[name + "_normal"], out[name + "_swap"]
        effects[name] = dict(
            ordinary=profile(p, before),
            query_interchange=contrast(p, after, before, "swap"),
            delta_mean=[
                float((before[j::2, 0] - p.original[j::2, 0]).mean()) for j in range(2)
            ],
        )
    assert out["all_normal"].equal(p.original)
    return dict(
        head=f"{i}.{h}", mass=stats, without_definition=redistributed, results=effects
    )


@torch.inference_mode()
def run(model, tag):
    t0 = time.perf_counter()
    p = Replay(model, tag)
    ref = states(tag)
    data = dict(tag=tag, n=p.n, arms={}, base=profile(p, p.original))
    for b in BRIDGES:
        name = ".".join(map(str, b))
        r = intervention(p, ref, b)
        data["arms"][name] = r
        print(
            tag,
            name,
            round(time.perf_counter() - t0, 1),
            [
                round(r[k]["fixed"][0], 3)
                for k in ("sender", "blockQ", "blockHead", "throughQ", "directQ")
            ],
            flush=True,
        )
    data["tags"] = tokens(p, ref)
    print(
        tag,
        "mass",
        [(k, [round(v, 3) for v in a]) for k, a in data["tags"]["mass"].items()][:3],
        "shift",
        [
            (k, round(data["tags"]["results"][k]["query_interchange"]["fixed"][0], 3))
            for k in (
                "all",
                "omit_both_system",
                "omit_prior",
                "omit_all_tags",
                "zeroV_all_tags",
            )
        ],
        flush=True,
    )
    save(OUT / f"bridge-{tag}.json", data)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    model = model_at()
    for tag in args.tags:
        run(model, tag)
