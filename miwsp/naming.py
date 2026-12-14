"""Test whether copying an opaque label is also the limiting step on compound names.

Restrict to positive rows of the synthetic balanced comparisons; reuse
unmodified prefix K/V. The appended syntax, with no answer, leads to the
initial fragment of three different function names. Optional prefaces
are diagnostic interventions only. Measure over *all* vocabulary items.
"""

from argparse import ArgumentParser
from copy import copy
from time import perf_counter
from transformers import DynamicCache
from .common import OUT, save, model_at, torch, tensors
from .replay import Replay
from .name_probe import START
from .stimuli import resources
from .opaque import metric
from .opaque_study import brief, STATES
from .preface import ACTIONS

CHOICES = [(21, 0), (21, 1), (21, 12), (21, 13), (24, 6), (25, 13), (27, 15)]


def prefix(action):
    assert action == "" or action in ACTIONS
    return (f"Next I will {action} the item.\n\n" if action else "") + START


@torch.inference_mode()
def extend(m, raw, action="", batch=12):
    tk, fmt = resources()
    s = prefix(action)
    p = copy(raw)
    p.tag = raw.tag + "-" + (action or "empty")
    p.cases = raw.cases[::2]
    p.n = len(p.cases)
    wanted, wrong, third, complete = [], [], [], []
    for c in p.cases:
        stem = c.prompt(fmt) + s
        ids = tk.encode(stem, add_special_tokens=False)
        complete.append(ids)
        a = c.calls[0]["name"]
        lookup = next(
            t["name"]
            for t in c.tools
            if t["name"].startswith(("read_", "show_", "fetch_"))
        )
        pin = next(t["name"] for t in c.tools if t["name"].startswith("pin_"))
        b = lookup if a == pin else pin
        d = next(t["name"] for t in c.tools if t["name"] not in (a, b))
        assert {a, b} == {lookup, pin}
        for arr, k in ((wanted, a), (wrong, b), (third, d)):
            seq = tk.encode(stem + k, add_special_tokens=False)
            assert seq[: len(ids)] == ids
            arr.append(seq[len(ids)])
    x = tensors(complete, m.device)
    start = raw.inputs["input_ids"].size(1) - 1
    assert torch.equal(x["input_ids"][:, : start + 1], raw.inputs["input_ids"][::2])
    length = x["input_ids"].size(1)
    assert length > start + 2
    p.inputs = x
    p.changes = raw.changes[::2]
    p.index = torch.arange(p.n)
    p.target = raw.target[::2]
    p.want, p.other, p.third = map(torch.tensor, (wanted, wrong, third))
    p.foil = p.other
    assert ((p.want != p.other) & (p.third != p.other) & (p.want != p.third)).all()
    p.x = m.model.embed_tokens(x["input_ids"][:, -1:]).transpose(0, 1)
    p.rope = m.model.rotary_emb(p.x, x["position_ids"][:, -1:])
    p.mask = x["attention_mask"][:, None, None, :-1].bool()
    # Avoid copying a large concatenated cache for every position.
    p.kv = [
        (
            k[::2].new_empty((p.n, 8, length - 1, 128)),
            v[::2].new_empty((p.n, 8, length - 1, 128)),
        )
        for k, v in raw.kv
    ]
    predicted = []
    for k in range(0, p.n, batch):
        a = slice(k, k + batch)
        cache = DynamicCache(config=m.config)
        for j, (keys, values) in enumerate(raw.kv):
            cache.update(keys[::2][a], values[::2][a], j)
        assert cache.get_seq_length() == start
        u = m.model(
            input_ids=x.input_ids[a, start:-1],
            position_ids=x.position_ids[a, start:-1],
            attention_mask=x.attention_mask[a, :-1],
            past_key_values=cache,
            use_cache=True,
        )
        assert cache.get_seq_length() == length - 1 and u.past_key_values is cache
        for j, layer in enumerate(cache.layers):
            p.kv[j][0][a] = layer.keys
            p.kv[j][1][a] = layer.values
        y = m(
            input_ids=x.input_ids[a, -1:],
            position_ids=x.position_ids[a, -1:],
            attention_mask=x.attention_mask[a],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        predicted.append(y.logits[:, 0])
        del u, y, cache
    p.reference = torch.cat(predicted)
    p.actual = metric(p.reference[None], p.want, p.other)[0]
    p.original = p.stats(p.reference[None])[0]
    h, z = p.capture(STATES)
    assert torch.equal(z, p.reference)
    return p, h


def attributed(m, p, s):
    # Fixed final RMS and unembedding. This decomposition alone cannot
    # determine whether a head's causal impact has the same sign.
    h = s[27]["post"].float()
    g = (h.square().mean(-1) + m.model.norm.variance_epsilon).rsqrt()
    read = (
        (m.lm_head.weight[p.want].float() - m.lm_head.weight[p.other].float())
        * m.model.norm.weight.float()
        * g[:, None]
    )
    out = []
    for i in range(28):
        o = m.model.layers[i].self_attn.o_proj.weight
        z = (read @ o.float()).view(p.n, 16, 128)
        scores = (z * s[i]["head"].float()).sum(-1)
        out.append(
            dict(
                layer=i,
                mean=scores.mean(0).tolist(),
                per_case=scores.tolist(),
                mlp=(read * s[i]["mlp"].float()).sum(-1).tolist(),
            )
        )
    return out


@torch.inference_mode()
def scan(p, s):
    # Apply a changed head gain to the last position. All other heads and
    # all cached inputs remain natural; later computations are allowed to respond.
    records = {}
    for i in sorted({j for j, h in CHOICES}):
        selected = [h for j, h in CHOICES if j == i]
        dims = [(), *[(h,) for h in selected]]
        if i == 21:
            dims.extend([(0, 1), (12, 13), (0, 1, 12, 13)])
        arms = [("ref", (), 1.0)] + [
            (str(i) + "_" + ("_".join(map(str, b))) + "_" + str(int(c)), b, c)
            for b in dims[1:]
            for c in (0.0, 2.0)
        ]

        def swap(layer, k, x):
            if layer == i and k == "head":
                x = x.clone()
                for j, (_, idx, gain) in enumerate(arms):
                    if len(idx):
                        x[j, :, list(idx)] = x[j, :, list(idx)] * gain
            return x

        y = p.run(fn=swap, start=i, x=s[i]["pre"][None].expand(len(arms), -1, -1))
        assert torch.equal(y[0], p.reference)
        r = metric(y, p.want, p.other)
        for j, (key, _, _) in enumerate(arms):
            records[key] = dict(score=brief(p, r[j]), raw=r[j].tolist())
        del y, r
    return records


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("split", choices=["source", "dev"])
    ap.add_argument("--styles", type=int, nargs="+", default=[2, 3, 1, 0])
    a = ap.parse_args()
    m = model_at()
    start = perf_counter()
    for style in a.styles:
        tag = f"cube-{a.split}-{style}"
        raw = Replay(m, tag)
        p, s = extend(m, raw)
        del raw
        d = attributed(m, p, s)
        arms = scan(p, s)
        x = dict(
            tag=tag,
            mode="forced syntax",
            full_identity=True,
            want=p.want.tolist(),
            other=p.other.tolist(),
            third=p.third.tolist(),
            cases=[c.uid for c in p.cases],
            direct=d,
            arms=arms,
        )
        save(OUT / f"naming-{tag}.json", x)
        print(
            tag,
            [
                (k, v["score"]["correct"], round(v["score"]["mean"], 1))
                for k, v in arms.items()
            ],
            round(perf_counter() - start, 1),
            flush=True,
        )
        del p, s


if __name__ == "__main__":
    main()
