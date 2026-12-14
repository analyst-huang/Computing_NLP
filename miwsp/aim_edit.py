"""From a one-word counterfactual preface to a static query edit.

At the name quote measure the W_Q displacement for a pin/check verb versus
a change verb. Decompose into the mean and difference of the two actions.
Use each as an optional write with its own geometric read. Protect ordinary
positions, genuine updates and independently constructed nonce names.
No example retrieval or computation outside the original forward pass.
"""

from functools import lru_cache
from argparse import ArgumentParser
from .common import model_at, OUT, WORK, save, torch
from .geometry import conditional
from .directions import guard_means, backgrounds
from .weights import Piece
from .cube_read import tags

L = 21
PAIR = (0, 1, 12, 13)
MASKS = dict(
    one=(1,),
    same=(0,),
    opposed=(12, 13),
    positive=(1, 13),
    neighbors=(0, 12),
    four=PAIR,
    rest=tuple(j for j in range(16) if j not in PAIR),
)


def load(path):
    return torch.load(WORK / (path + ".pt"), mmap=True, weights_only=True)


@lru_cache(maxsize=1)
def bank():
    x = load("before_q")
    y = x[L, "ln1"].float()
    z = backgrounds()
    a = z[L, "ln1"].float()
    kinds = ("plain_prompt", "plain_reply", "tool_prompt", "tool_reply")
    result = {tag: y[[j for j, g in enumerate(x["kind"]) if g == tag]] for tag in kinds}
    for tag in ("pre", "call", "end"):
        result[tag] = a[
            [
                j
                for j, (_, _, r, _) in enumerate(z["info"])
                if tag
                == (
                    "pre"
                    if r in ("start", "abstain")
                    else "end" if r in ("more", "stop") else "call"
                )
            ]
        ]
    assert all(len(t) > 0 for t in result.values())
    return result


@lru_cache(maxsize=1)
def powers():
    c = torch.zeros(2048, 2048, dtype=torch.float64)
    for t in bank().values():
        x = t.double()
        c.add_(x.T @ x / len(x))
    a, b = torch.linalg.eigh(c)
    return a.flip(0).clamp_min(0), b.flip(1).T.contiguous()


def act(m, z):
    return m.model.layers[L].input_layernorm(z).float()


def cubes(m, split):
    out = []
    for tag in tags(split):
        v = load("aim-" + tag)["states"]
        out.append({k: act(m, x[L]["pre"]) for k, x in v.items()})
    return out


def purpose(split, kind):
    z = load("purpose-" + kind + "-" + split)
    assert z["device"] == "cpu"
    y = z["name"].float()
    if kind == "role":
        assert len(y) == 192 and torch.all(z["goal"][:, 0] == 2)
        return [y[:96], y[96:]]
    assert len(y) == 288 and torch.equal(z["goal"][:, 0], torch.arange(288) % 3)
    return list(y.view(24, 12, -1).transpose(0, 1))


def nonce(m, split):
    return [act(m, load(f"last-opaque-{split}-{k}")[L]["pre"]) for k in (0, 1)]


def read(m, c, scope, metric):
    anchors = list(guard_means(L, "ln1"))
    anchors += [x.mean(0) for x in bank().values()]
    anchors += [x.mean(0) for x in nonce(m, "source")]
    anchors += [x.mean(0) for x in purpose("source", "role")]
    targets = [[c[j]["empty"].mean(0) for j in (k, k + 2)] for k in (0, 1)]
    if scope in ("cued", "both", "all", "isolated"):
        g = purpose("source", "goal")
        for j, v in enumerate(g):
            if j % 3 == 2 or j < 3 or scope == "isolated":
                anchors.append(v.mean(0))
            elif (
                (scope == "cued" and j // 3 == 2)
                or (scope == "both" and j // 3 in (1, 2))
                or scope == "all"
            ):
                targets[1 - j % 3].append(v.mean(0))
    if scope == "dense":
        # Neutral and opposite prefaces provide a second way to ask for
        # a change explicitly. Prevent the correction overriding it.
        for v in c:
            anchors.extend([v["opposite"].mean(0), v["verb"].mean(0)])
    a, b = [torch.stack(z).mean(0) for z in targets]
    t = (a + b) / 2
    s = (a - b) / 2
    guards = anchors + [x - k for z, k in zip(targets, [a, b]) for x in z[:-1]]
    r = conditional(t, guards + [s], powers(), metric)
    p = conditional(s, guards + [t], powers(), metric)
    test = torch.stack([x for g in targets for x in g]) @ torch.stack([r, p]).T
    assert (test[:, 0] - 1).abs().max() < 1e-3
    assert (
        test[:, 1] - torch.tensor([1.0] * len(targets[0]) + [-1.0] * len(targets[1]))
    ).abs().max() < 1e-3
    assert (torch.stack(anchors) @ torch.stack([r, p]).T).abs().max() < 1e-3
    return r, p


def writes(m, c, control):
    q = m.model.layers[L].self_attn.q_proj.weight.float()
    displacement = [q @ (w["match"] - w[control]).mean(0) for w in c]
    a, b = [torch.stack(displacement[j::2]).mean(0) for j in (0, 1)]
    return (a + b) / 2, (a - b) / 2


def regions(heads):
    chunks = []
    for h in heads:
        if chunks and h == chunks[-1][1]:
            chunks[-1][1] += 1
        else:
            chunks.append([h, h + 1])
    return [slice(a * 128, b * 128) for a, b in chunks]


def settings():
    # Keep a factorial for locus, direction, control and strength. All
    # directions use construction prompts irrespective of evaluation split.
    for label in MASKS:
        yield "loc" + label, "pure", "soft512", "opposite", label, 1.0, 1.0
    for suffix, metric in [("wide", "soft128"), ("eq", "cut512"), ("plain", "raw")]:
        yield "metric" + suffix, "pure", metric, "opposite", "four", 1.0, 1.0
    for u in ("dense", "cued", "both", "isolated", "all"):
        yield "use" + u, u, "soft512", "opposite", "four", 1.0, 1.0
    for c, kind in [("opposite", "anti"), ("empty", "initial"), ("verb", "neutral")]:
        for tag, w, r in (
            ("alone", 1.0, 0.0),
            ("verb", 0.0, 1.0),
            ("half", 0.5, 0.5),
            ("mild", 0.25, 0.25),
            ("boost", 1.5, 1.5),
            ("less", 0.5, 0.0),
            ("negative", -0.5, -0.5),
            ("normal", 1.0, 1.0),
        ):
            if c == "opposite" and tag == "normal":
                continue
            yield kind + tag, "pure", "soft512", c, "four", w, r


@lru_cache(maxsize=1)
@torch.inference_mode()
def plans(m):
    c = cubes(m, "source")
    lookup = lru_cache(maxsize=None)(lambda u, metric: read(m, c, u, metric))
    v = {k: writes(m, c, k) for k in ("opposite", "empty", "verb")}
    recipes = {}
    for name, u, metric, k, h, w, r in settings():
        label = "aim" + name
        ops = []
        for i, (a, b, s) in enumerate(zip(lookup(u, metric), v[k], (w, r))):
            if not s:
                continue
            for loc in regions(MASKS[h]):
                ops.append(
                    Piece(
                        label + "_" + str(i) + "_" + str(loc.start),
                        L,
                        "q",
                        b[loc].clone(),
                        a.clone(),
                        s,
                        row=loc.start,
                    )
                )
        recipes[label] = ops
    return recipes


@torch.inference_mode()
def assess(m):
    c = cubes(m, "source")
    d = cubes(m, "dev")
    seen = {}
    inputs = {f"cube_{j}": v["empty"] for j, v in enumerate(d)}
    inputs.update({"bg_" + k: v for k, v in bank().items()})
    for i, a in enumerate(nonce(m, "dev")):
        inputs["opaque" + str(i)] = a
    for k in ("role", "goal"):
        if (WORK / f"purpose-{k}-dev.pt").is_file():
            for i, a in enumerate(purpose("dev", k)):
                inputs[k + str(i)] = a
    for j, (scope, metric) in enumerate(
        dict.fromkeys((row[1], row[2]) for row in settings())
    ):
        scope_name = scope + "_" + metric
        v = torch.stack(read(m, c, scope, metric))
        seen[scope_name] = {}
        for tag, x in inputs.items():
            z = x @ v.T
            seen[scope_name][tag] = dict(
                n=len(x),
                mean=z.mean(0).tolist(),
                rms=z.square().mean(0).sqrt().tolist(),
                max=z.abs().max(0).values.tolist(),
                above=(z.abs() > 0.5).sum(0).tolist(),
            )
        p = seen[scope_name]
        print(
            scope_name,
            [[round(a, 2) for a in p["cube_" + str(i)]["mean"]] for i in range(4)],
            *[
                round(max(p[t]["rms"]), 2)
                for t in ["bg_plain_reply", "bg_tool_reply", "opaque0", "opaque1"]
            ],
            flush=True,
        )
    return seen


if __name__ == "__main__":
    ap = ArgumentParser()
    a = ap.parse_args()
    m = model_at()
    result = assess(m)
    save(OUT / "aim-read.json", result)
