"""Causal localization for the last common token before a tool name.

The sign for scoring always refers to the recipient. Use a different
single-token name pair in each domain. Estimate direct head writes,
then run actual interchanges of the final-position residual stream only.
The complete prefix including all K/V tensors stays with the recipient.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import OUT, WORK, model_at, torch, save
from .replay import Replay
from .opaque import refs, MOVES, metric

KEYS = (
    "query",
    "names",
    "descriptions",
    "order",
    "query_descriptions",
    "query_names",
    "all",
)
STATES = ("pre", "mid", "post", "mlp", "att", "head", "q", "k", "v")


def collect(m, tag):
    name, split, k = tag.split("-")
    assert name == "opaque"
    p = Replay(m, tag)
    p.want, p.other = refs(split, int(k))
    p.actual = metric(p.reference[None], p.want, p.other)[0]
    out = WORK / f"last-{tag}.pt"
    if not out.exists():
        s, raw = p.capture(STATES)
        assert torch.equal(raw, p.reference)
        torch.save(s, out.with_suffix(".tmp"))
        out.with_suffix(".tmp").replace(out)
    else:
        s = torch.load(out, mmap=True, weights_only=True)
        assert torch.equal(p.readout(s[27]["post"][None])[0], p.reference)
    return p, s


def direct(m, p, s):
    rms = (
        s[27]["post"].float().square().mean(-1) + m.model.norm.variance_epsilon
    ).rsqrt()
    W = m.lm_head.weight
    linear = (
        (W[p.want].float() - W[p.other].float())
        * m.model.norm.weight.float()
        * rms[:, None]
    )
    terms = []
    for i in range(28):
        o = p.layers[i].self_attn.o_proj.weight
        w = (linear @ o.float()).view(p.n, 16, 128)
        contrib = (s[i]["head"].float() * w).sum(-1)

        def marginal(k):
            return (s[i][k].float() * linear).sum(-1)

        def donor(k):
            return (
                (
                    (s[i]["head"][torch.arange(p.n) ^ MOVES[k]].float() * w).sum(-1)
                    - contrib
                )
                .mean(0)
                .tolist()
            )

        terms.append(
            dict(
                i=i,
                own=contrib.mean(0).tolist(),
                query=donor("query"),
                labels=donor("names"),
                att=float(marginal("att").mean()),
                mlp=float(marginal("mlp").mean()),
                before=float(marginal("pre").mean()),
                after=float(marginal("post").mean()),
            )
        )
    return terms


def brief(p, z):
    return dict(
        n=len(z),
        correct=int(z[:, 1].sum()),
        foil=int(z[:, 2].sum()),
        mean=float(z[:, 0].mean()),
        delta=float((z[:, 0] - p.actual[:, 0]).mean()),
        changed=int((z[:, 3] != p.actual[:, 3]).sum()),
        gains=int(((z[:, 1] > 0) & (p.actual[:, 1] == 0)).sum()),
        loss=int(((p.actual[:, 1] > 0) & (z[:, 1] == 0)).sum()),
    )


def swaps(p, s, depths):
    idx = torch.arange(p.n)
    masks = {k: idx ^ MOVES[k] for k in KEYS}
    out = {}
    for i in depths:
        x = s[i]["pre"] if i < 28 else s[27]["post"]
        y = torch.stack([x] + [x[v] for v in masks.values()])
        logits = p.run(start=i, x=y)
        assert torch.equal(logits[0], p.reference)
        if i in (0, 28):
            for j, v in enumerate(masks.values()):
                if i == 0:
                    assert torch.equal(logits[j + 1], p.reference)
                if i == 28:
                    assert torch.equal(logits[j + 1], p.reference[v])
        z = metric(logits, p.want, p.other)
        out[i] = {k: brief(p, val) for k, val in zip(["self", *masks], z)}
    return out


def ranking(rows):
    r = {}
    for key in ("own", "query", "labels"):
        z = torch.stack([torch.tensor([x[key] for x in row["direct"]]) for row in rows])
        scores = z.mean(0).flatten()
        top = scores.argsort(descending=(key == "own"))
        r[key] = [
            dict(layer=int(i) // 16, head=int(i) % 16, value=float(scores[i]))
            for i in top
        ]
    return r


@torch.inference_mode()
def main():
    p = ArgumentParser()
    p.add_argument("split", choices=["source", "dev"])
    p.add_argument("--direct", action="store_true")
    a = p.parse_args()
    m = model_at()
    start = perf_counter()
    data = []
    for k in (0, 1):
        tag = f"opaque-{a.split}-{k}"
        trace, s = collect(m, tag)
        d = dict(
            tag=tag,
            base=brief(trace, trace.actual),
            direct=direct(m, trace, s),
            prediction=trace.actual.tolist(),
            all_logits_cached=True,
        )
        data.append(d)
        save(
            OUT / f"opaque-direct-{a.split}.json",
            dict(data=data, ranking=ranking(data)),
        )
        print(tag, d["base"], ranking(data)["own"][:4], flush=True)
    if a.direct:
        return
    for k in (0, 1):
        tag = f"opaque-{a.split}-{k}"
        trace, s = collect(m, tag)
        z = {}
        for i in range(28, -1, -1):
            z.update(swaps(trace, s, [i]))
            if not i % 4:
                print(
                    tag,
                    i,
                    [z[i][k]["correct"] for k in KEYS],
                    round(perf_counter() - start, 1),
                    flush=True,
                )
                save(OUT / f"opaque-swap-{a.split}-{k}.json", z)


if __name__ == "__main__":
    main()
