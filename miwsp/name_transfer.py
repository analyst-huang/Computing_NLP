"""Do heads involved in binding transmit the *operation* supplied by a preface?

Counterfactual prefaces differ by one verb. Each arm uses the recipient
cache all the way through generation. A transplanted Q is read from the
donor history and rotated using the recipient position. Compare moving
the computed attention output, exchanging the query, and varying neither.
All generation decisions are over the full vocabulary.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import model_at, WORK, OUT, save, torch
from .replay import Replay, apply_rotary_pos_emb
from .opaque import metric
from .opaque_study import brief
from .naming import extend, attributed

LAYERS = [
    (18, 11),
    (19, 11),
    (20, 1),
    (21, 0),
    (21, 1),
    (21, 12),
    (21, 13),
    (22, 4),
    (23, 0),
    (24, 6),
    (25, 13),
    (27, 15),
]
BLOCKS = (0, 8, 12, 14, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28)


def rotated(p, x, i):
    b = p.layers[i]
    a = b.self_attn
    q = a.q_norm(a.q_proj(b.input_layernorm(x)).view(p.n, 16, 1, 128))
    return apply_rotary_pos_emb(q, q, *p.rope)[0].squeeze(2)


def before(s, i):
    return s[i]["pre"] if i < 28 else s[27]["post"]


def score(p, y):
    return metric(y, p.want, p.third)


def donors(m, raw, style, split):
    records = {}
    axes = {}
    stems = []
    for name in ("match", "opposite", "verb", "empty"):
        cue = {
            "match": ("pin" if style % 2 == 0 else "check"),
            "opposite": "change",
            "verb": "describe",
            "empty": "",
        }[name]
        p, s = extend(m, raw, cue)
        stems.append(p.inputs["input_ids"])
        p.other, p.third = p.third, p.other
        out = attributed(m, p, s)
        p.other, p.third = p.third, p.other
        p.actual = score(p, p.reference[None])[0]
        records[name] = dict(
            cue=cue, summary=brief(p, p.actual), raw=p.actual.tolist(), direct=out
        )
        axes[name] = s
        if name != "empty":
            del p
    for ids in stems[1:3]:
        d = (stems[0] != ids).sum(1)
        assert d.min() == d.max() == 1
    assert p.tag.endswith("-empty")
    return p, axes, records


def interchanges(p, axes):
    rows = {}
    for i in BLOCKS:
        a = list(axes)
        y = p.run(start=i, x=torch.stack([before(axes[k], i) for k in a]))
        assert torch.equal(y[-1], p.reference)
        obs = score(p, y)
        if i == 0:
            assert torch.equal(y, y[-1].expand_as(y))
        if i == 28:
            for k, values in zip(a, obs):
                assert torch.equal(
                    values, score(p, p.readout(before(axes[k], i)[None]))[0]
                )
        rows[i] = {k: brief(p, u) for k, u in zip(a, obs)}
        del y
    return rows


def paths(p, axes, layer):
    s = axes["empty"][layer]
    heads = [(h,) for i, h in LAYERS if i == layer]
    if layer == 21:
        heads.extend([(0, 1), (12, 13), (0, 1, 12, 13)])
    heads.append(tuple(range(16)))
    targets = [("empty", "q", (0,))] + [
        (a, b, h) for h in heads for a in ("match", "opposite") for b in ("q", "head")
    ]
    queries = {name: rotated(p, d[layer]["pre"], layer) for name, d in axes.items()}
    assert torch.equal(queries["empty"], s["q"])
    obs = {}
    for k in range(0, len(targets), 6):
        choices = targets[k : k + 6]

        def move(i, site, x):
            if i == layer and site in ["q", "head"]:
                x = x.clone()
                for j, (name, what, hs) in enumerate(choices):
                    if site == what:
                        d = queries[name] if what == "q" else axes[name][layer][what]
                        x[j, :, list(hs)] = d[:, list(hs)]
            return x

        y = p.run(fn=move, start=layer, x=s["pre"][None].expand(len(choices), -1, -1))
        if not k:
            assert torch.equal(y[0], p.reference)
        vals = score(p, y)
        for (name, what, hs), r in zip(choices, vals):
            key = (
                name
                + "_"
                + what
                + "_"
                + ("_".join(map(str, hs)) if len(hs) < 16 else "all")
            )
            obs[key] = dict(score=brief(p, r), raw=r.tolist())
        del y
    return obs


@torch.inference_mode()
def run(m, split, style):
    tag = f"cube-{split}-{style}"
    raw = Replay(m, tag)
    start = perf_counter()
    p, axes, records = donors(m, raw, style, split)
    del raw
    path = WORK / ("aim-" + tag + ".pt")
    slim = {
        name: {
            i: {k: t for k, t in v.items() if k in ("pre", "q", "head", "post")}
            for i, v in s.items()
        }
        for name, s in axes.items()
    }
    cache = dict(
        states=slim, ids=p.inputs["input_ids"], goals=[p.want, p.other, p.third]
    )
    torch.save(cache, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    print(
        tag,
        "base",
        [(a, v["summary"]["correct"]) for a, v in records.items()],
        round(perf_counter() - start, 2),
        flush=True,
    )
    stream = interchanges(p, axes)
    print(
        tag,
        "swaps",
        [r["match"]["correct"] for r in stream.values()],
        round(perf_counter() - start, 1),
        flush=True,
    )
    routes = {}
    for i in sorted({i for i, h in LAYERS}, key=lambda i: abs(i - 21)):
        routes[i] = paths(p, axes, i)
        print(
            tag,
            i,
            [v["score"]["correct"] for v in routes[i].values()],
            round(perf_counter() - start, 1),
            flush=True,
        )
    save(
        OUT / ("aim-" + tag + ".json"),
        dict(
            n=p.n,
            identity=True,
            records=records,
            stream=stream,
            routes=routes,
            ids=[c.uid for c in p.cases],
        ),
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("split", choices=["source", "dev"])
    parser.add_argument("--styles", nargs="+", type=int, default=[2, 3, 1, 0])
    args = parser.parse_args()
    m = model_at()
    for style in args.styles:
        run(m, args.split, style)
