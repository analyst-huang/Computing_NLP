"""Post-lock causal test of an unexpected ordinary word-fragment response.

Nothing here constructs an edit. Use the locked MI program against
noadvance, which differs at just two layer-27 cells. Observe BF16 activations,
swap matched reads, nominate upstream sources and track the probability
of even reaching the tested fragment under each unchanged prompt.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from hashlib import sha256
import json
from time import perf_counter
from .common import (
    torch,
    OUT,
    WORK,
    RELEASE,
    tensors,
    model_at,
    save,
    digest,
    resources,
)
from .weights import read
from .branches import Program
from .free import fingerprint
from .freeze import verify
from wsp.probe import PREFIX

CELLS = [44, 2708]
STEMS = "sp st tr gr fl cr br dr".split()
# First eight for proposals. Next sixteen for causal tests. Keep the
# motivating example from inherited prose separately, at the end.
SCENES = [
    ("an island", "While walking along the beach, Jean came across a"),
    ("a garden", "I found some yellow leaves and a"),
    ("a barn", "Between the tractor and the hay was a"),
    ("an airport", "By the door, a"),
    ("a morning walk", "Next to the bridge we noticed a"),
    ("a classroom", "On the back of the chair lay a"),
    ("a postcard", "On one side of the card was a"),
    ("a roadside stall", "As the sun came up I spotted a"),
    ("a forest", "Near the edge of the forest there was a"),
    ("a lake", "There was a shadow on the water and a"),
    ("a kitchen", "A curious child pointed to a"),
    ("a balcony", "Perched on the railing was a"),
    ("a train ride", "Beyond the station we could just see a"),
    ("a valley", "I picked up my binoculars and followed a"),
    ("a busy cafe", "She reached into her bag and produced a"),
    ("a schoolyard", "When we arrived, we were greeted by a"),
    ("a snowy field", "Among the bare branches he saw a"),
    ("a castle", "Beneath the window I saw a"),
    ("a workshop", "The last thing he needed was a"),
    ("the park", "The twins spent all morning following a"),
    ("a hotel", "The caretaker brought me a"),
    ("an orchard", "Nobody had expected to find a"),
    ("a cliff", "A small crack in the rock sheltered a"),
    ("the city museum", "The latest exhibit includes a"),
]
BASELINE = (
    "a quiet railway station",
    "The clock above the ticket window had stopped at ten past four. A strip of winter sun lay across the tracks. In the empty waiting room, a",
)
DISCO = list(range(8))
HELD = list(range(8, 24))
NAMES = ["common", "separation", "up"]


def inputs():
    tk, f = resources()
    rows = []
    ids = [tk.encode(" " + s, add_special_tokens=False) for s in STEMS]
    assert all(len(q) == 1 for q in ids) and ids[0] == [978]
    assert len(set(SCENES)) == 24
    for place, s in SCENES + [BASELINE]:
        user = [dict(role="user", content=f"Write an opening paragraph about {place}.")]
        context = f._format_prompt(user, []) + PREFIX + s
        history = tk.encode(context, add_special_tokens=False)
        group = [tk.encode(context + " " + a, add_special_tokens=False) for a in STEMS]
        for x, y in zip(group, ids, strict=True):
            assert x == history + y
        rows.append(group)
    return rows


def projectors(m):
    """Fold physical gate/up rows into the actual MLP/attention writers."""
    last = m.model.layers[27]
    g = last.mlp.gate_proj.weight[CELLS].float()
    u = last.mlp.up_proj.weight[CELLS].float()
    matrix = torch.stack((g.mean(0), (g[0] - g[1]) / 2, u.mean(0)))
    q = matrix * last.post_attention_layernorm.weight.float()
    terms = {}
    for j, b in enumerate(m.model.layers):
        for k, p in [("attn", b.self_attn.o_proj), ("mlp", b.mlp.down_proj)]:
            if k == "mlp" and j == 27:
                continue
            terms[p] = (k, j, q @ p.weight.float())
    return terms, q


def logits(m, mid, x, g, u):
    block = m.model.layers[27].mlp
    w = block.down_proj(block.act_fn(g) * u)
    return m.lm_head(m.model.norm(mid + w)[:, -1:])[:, 0]


def stats(z, reference):
    a = reference.float().log_softmax(-1)
    b = z.float().log_softmax(-1)
    return dict(
        kl=(a.exp() * (a - b)).sum(1).tolist(),
        best=b.argmax(1).tolist(),
        lexical_gap=(b[:, 484] - b[:, 6044]).tolist(),
        tool=b[:, 151657].tolist(),
    )


def signal(g, u):
    return torch.stack((g.mean(1), (g[:, 0] - g[:, 1]) / 2, u.mean(1)), dim=1)


def substitute(m, mid, reference, natural):
    last = m.model.layers[27]
    x = last.post_attention_layernorm(mid)
    g = last.mlp.gate_proj(x)
    u = last.mlp.up_proj(x)
    direct = logits(m, mid, x, g, u)
    assert torch.equal(natural, direct)
    gate = g[:, -1, CELLS].float()
    strength = u[:, -1, CELLS].float()
    out = (last.mlp.act_fn(g) * u)[:, -1, CELLS].float()
    axes = signal(gate, strength)
    # Carry along the very small difference between the two up rows.
    assert torch.equal(
        torch.stack((axes[:, 0] + axes[:, 1], axes[:, 0] - axes[:, 1]), 1), gate
    )
    peer = torch.arange(len(axes), device=mid.device) ^ 1
    trials = {}
    for n in range(8):
        a = axes.clone()
        for j in range(2):
            if n & (1 << j):
                a[:, j] = axes[peer, j]
        left = g.clone()
        left[:, -1, CELLS] = torch.stack((a[:, 0] + a[:, 1], a[:, 0] - a[:, 1]), 1).to(
            g
        )
        right = u.clone()
        if n & 4:
            right[:, -1, CELLS] = strength[peer].to(u)
        z = logits(m, mid, x, left, right)
        if n == 0:
            assert torch.equal(z, natural)
        trials[str(n)] = stats(z, reference)
    return (
        dict(
            gate=gate.tolist(),
            up=strength.tolist(),
            output=out.tolist(),
            readers=axes.tolist(),
            swap=trials,
        ),
        axes,
    )


def run_one(m, seq, reference, terms, q):
    last = m.model.layers[27]
    writing = defaultdict(list)
    middles = []

    def collect(b, args):
        kind, j, p = terms[b]
        assert j == len(writing[kind])
        value = args[0][:, -1].float()[:, None, :] * p[None, :, :]
        if kind == "attn":
            value = value.reshape(len(value), 3, 16, 128).sum(3)
        writing[kind].append(value)

    with ExitStack() as ctx:
        for b in terms:
            ctx.enter_context(b.register_forward_pre_hook(collect))
        ctx.enter_context(
            last.post_attention_layernorm.register_forward_pre_hook(
                lambda b, args: middles.append(args[0])
            )
        )
        z = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
    (mid,) = middles
    values, axes = substitute(m, mid, reference["top"], z)
    h = mid[:, -1].float()
    rms = (h.square().mean(1) + last.post_attention_layernorm.variance_epsilon).sqrt()
    e = m.model.embed_tokens(seq["input_ids"][:, -1]).float()
    embed = e @ q.T / rms[:, None]
    edges = {
        k: torch.stack(v, 2) / rms[:, None, None, None] for k, v in writing.items()
    }
    estimate = embed + sum(x.sum((2, 3)) for x in edges.values())
    values.update(
        rms=rms.tolist(),
        embedding=embed.tolist(),
        reconstruction=estimate.tolist(),
        deviation=(estimate - axes).abs().amax(0).tolist(),
        previous=reference["top"].argmax(1).tolist(),
        chance=reference["chance"],
    )
    return values, {k: t.cpu() for k, t in edges.items()}


def nominate(table):
    # Only 8 proposed contexts. Nomination uses sp vs st, one ID changed.
    ranking = {}
    for kind, series in table.items():
        scores = torch.stack(series)
        diff = scores[:, 0] - scores[:, 1]
        a = diff[DISCO].mean(0)
        check = diff[HELD].mean(0)
        result = {}
        for i, key in enumerate(NAMES):
            ids = a[i].flatten().abs().argsort(descending=True, stable=True)[:12]
            entries = []
            for index in ids.tolist():
                layer, unit = divmod(index, a.shape[-1])
                entries.append(
                    dict(
                        layer=layer,
                        unit=unit,
                        nomination=float(a[i, layer, unit]),
                        check=float(check[i, layer, unit]),
                    )
                )
            result[key] = entries
        ranking[kind] = result
    return ranking


@torch.inference_mode()
def run(device):
    sealed = verify()
    assert sealed["models"]["mi"]
    original = model_at(device=device)
    ref = json.loads((RELEASE / "compiled.json").read_text())
    assert fingerprint(original) == ref["original"]
    p = Program(
        original,
        {"other": read(RELEASE / "noadvance"), "plus": read(RELEASE / "advance")},
    )
    rows = inputs()
    seq = [tensors(x, device) for x in rows]
    token = sha256(json.dumps(rows).encode()).hexdigest()
    start = perf_counter()
    with p.changed(1):
        assert fingerprint(original) == ref["variants"]["noadvance"]["sha256"]
        previous = []
        for s in seq:
            z = original(**s, use_cache=False, logits_to_keep=1).logits[:, 0]
            prior = {k: v[:, :-1] for k, v in s.items()}
            pred = original(**prior, use_cache=False, logits_to_keep=1).logits[:, 0]
            prob = pred.float().softmax(-1)
            assert torch.equal(prob[0].expand_as(prob), prob)
            previous.append(dict(top=z, chance=prob[0, s["input_ids"][:, -1]].tolist()))
    results = []
    units = defaultdict(list)
    with p.changed(3):
        assert fingerprint(original) == ref["variants"]["mi"]["sha256"]
        terms, q = projectors(original)
        for i, (s, r) in enumerate(zip(seq, previous, strict=True)):
            v, edges = run_one(original, s, r, terms, q)
            results.append(v)
            for kind, t in edges.items():
                units[kind].append(t)
            print(
                i,
                round(perf_counter() - start, 1),
                round(v["swap"]["0"]["kl"][0], 6),
                flush=True,
            )
    assert fingerprint(original) == ref["original"]
    name = f"intrusion-{device}"
    folder = WORK / name
    folder.mkdir(exist_ok=True)
    items = {k: torch.stack(series) for k, series in units.items()}
    h = folder / "contributions.pt"
    if h.exists():
        data = torch.load(h, weights_only=True)
        for k, x in items.items():
            assert torch.equal(x, data[k])
    else:
        torch.save(items, h)
    note = dict(
        device=device,
        inputs=token,
        cache=digest(h),
        stems=STEMS,
        scenes=SCENES + [BASELINE],
        readers=NAMES,
        rows=results,
        sources=nominate(units),
    )
    file = OUT / (name + ".json")
    note = json.loads(json.dumps(note))
    if file.exists():
        assert note == json.loads(file.read_text())
    else:
        save(file, note)
    verify()


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--device", default="cpu")
    args = a.parse_args()
    run(args.device)
