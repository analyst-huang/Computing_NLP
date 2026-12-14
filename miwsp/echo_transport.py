"""Follow a single causal signal through the key/value cache into a later stop.

Construct two different boundary states for precisely the same task by
swapping only the layer-17 incremental MLP write with its single-word
polarity partner. Re-run the same factual continuation. Move K, V, one
layer, or one group from one cache to the other. Earlier positions and
every continuation token are fixed. Testing the direct cache edge does
not constrain paths downstream of the affected attention output.
"""

from argparse import ArgumentParser
from copy import copy
from collections import defaultdict
from time import perf_counter
from .common import WORK, OUT, torch, model_at, save
from .echo_probe import endings
from .echo_turn import END, reload
from .echo_read import reads
from .replay import Replay
from .weights import read, variant
from .offtarget import measure
from .role_trace import intervene
from .free import fingerprint

LAYERS = tuple(range(18, 28))
UNIT = 642


def bifurcation(m, p, idx):
    # Here t0 is forwarded on its own. All earlier positions are the
    # original. Future continuations use their own cached t0 states.
    x = p.inputs
    inputs = dict(
        input_ids=x["input_ids"][idx, -1:],
        attention_mask=x["attention_mask"][idx],
        position_ids=x["position_ids"][idx, -1:],
    )
    return inputs


def project(m, inputs, state):
    return m.model(**inputs, past_key_values=state, use_cache=True)


def alternate(m, inputs, idx, p, ref):
    b = m.model.layers[17].mlp
    out = {}
    for arm in ("own", "partner", "removed"):

        def move(mod, args, y):
            if arm == "own":
                return y
            if arm == "removed":
                return ref
            d = y.float() - ref.float()
            return (ref.float() + d[torch.arange(len(idx)) ^ 1]).to(y)

        with intervene([(b, move)]):
            out[arm] = project(m, inputs, reload(p, idx)).past_key_values
    for a, b in zip(out["own"].layers[:18], out["partner"].layers[:18]):
        assert torch.equal(a.keys, b.keys)
        assert torch.equal(a.values, b.values)
    return out


def hybrid(older, newer, plan):
    # Shallow copy, letting DynamicLayer.UPDATE allocate the appended keys
    # and values. Never change the stored observations in-place.
    h = copy(older)
    h.layers = [copy(q) for q in older.layers]
    if callable(plan):
        plan(h, older, newer)
        return h
    for i, field, heads in plan:
        a = h.layers[i]
        old = getattr(a, field)
        new = getattr(newer.layers[i], field)
        assert torch.equal(old[:, :, :-1], new[:, :, :-1])
        if heads is None:
            setattr(a, field, new)
        else:
            ids = list(heads)
            x = old.clone()
            x[:, ids, -1] = new[:, ids, -1]
            setattr(a, field, x)
    return h


def combo(order, fields=("keys", "values")):
    return [(i, f, None) for i in order for f in fields]


def schemes(focus):
    yield "all", combo(LAYERS)
    yield "keys", combo(LAYERS, ("keys",))
    yield "values", combo(LAYERS, ("values",))
    if not focus:
        for i in LAYERS:
            for field in ("keys", "values", "both"):
                w = ("keys", "values") if field == "both" else (field,)
                yield f"{field}{i}", combo([i], w)
    else:
        for i, field in focus:
            for j in range(8):
                yield f"{field}{i}.{j}", [(i, field, [j])]
            yield f"{field}{i}", [(i, field, None)]
        yield "joint", [(i, f, None) for i, f in focus]


def compute(m, tokens, caches, p, idx, r, focus, both, custom=None):
    core = m.model.layers[18]
    n = len(idx)
    k = len(tokens[0])
    x = p.inputs
    more = dict(
        input_ids=torch.tensor(tokens),
        attention_mask=torch.cat(
            [x["attention_mask"][idx], torch.ones((n, k), dtype=torch.long)], 1
        ),
        position_ids=x["position_ids"][idx, -1:] + 1 + torch.arange(k)[None],
    )
    captured = {}

    def remember(mod, args, kw):
        captured["inputs"] = args[0]
        captured["kwargs"] = {k: v for k, v in kw.items() if k != "past_key_values"}

    verify = {}
    handle = core.register_forward_pre_hook(remember, with_kwargs=True)
    try:
        for name, c in caches.items():
            verify[name] = m.lm_head(
                project(m, more, hybrid(c, c, [])).last_hidden_state[:, -1]
            )
            if name == "own":
                common = captured["inputs"]
            else:
                assert torch.equal(common, captured["inputs"])
    finally:
        handle.remove()
    b = m.model.layers[27].mlp
    kw = captured["kwargs"]
    log = {}

    def replay(label, source, dest, plan, expected=None):
        seen = {}

        def capture(mod, args, y):
            if mod is b:
                seen["read"] = args[0][:, -1].float() @ r
            else:
                seen[mod] = y[:, -1, UNIT].float()

        c = hybrid(caches[source], caches[dest], plan)
        z = common
        with intervene([(u, capture) for u in (b, b.gate_proj, b.up_proj)]):
            for lyr in m.model.layers[18:]:
                z = lyr(z, past_key_values=c, **kw)
        logits = m.lm_head(m.model.norm(z)[:, -1])
        if expected:
            assert torch.equal(logits, verify[expected]), (
                label,
                float((logits - verify[expected]).abs().max()),
            )
        s = measure(logits, END)
        log[label] = torch.stack(
            [s[:, 0], s[:, 1], seen["read"], seen[b.gate_proj], seen[b.up_proj]], 1
        )

    for name in caches:
        replay(name, name, name, [], name)
    for key, w in (schemes(focus) if custom is None else custom):
        replay(key, "own", "partner", w, "partner" if key == "all" else None)
        if both or key in ("all", "keys", "values", "joint"):
            replay(
                "recover_" + key, "partner", "own", w, "own" if key == "all" else None
            )
    return log


def aggregate(table):
    base = table["own"]
    alt = table["partner"]
    stop = torch.arange(len(base)) % 2 == 1
    sign = stop.float() * 2 - 1
    out = {}
    for key, v in table.items():
        act = v[:, 1] == END
        restore = key.startswith("recover_")
        orig = alt if restore else base
        direction = sign if restore else -sign
        out[key] = dict(
            n=len(v),
            hit=int((act & stop).sum()),
            wrong=int((act & ~stop).sum()),
            flips=int((act != (orig[:, 1] == END)).sum()),
            margin=float(((v - orig)[:, 0] * direction).mean()),
            read=float(((v - orig)[:, 2] * direction).mean()),
            gate=float(((v - orig)[:, 3] * direction).mean()),
            positive=float(v[stop, 2].mean()),
            negative=float(v[~stop, 2].mean()),
        )
    return out


@torch.inference_mode()
def trial(m, tag, split, flavor, style, focus, both):
    t = perf_counter()
    cfg = f"cube-{split}-{flavor}"
    p = Replay(m, cfg)
    ext = endings(p, style)
    r = reads(kind="null")[0]
    ops = read(WORK / "plans" / tag)
    assert {w.layer for w in ops} == {17, 27}
    assert [w.row for w in ops if w.layer == 27 and w.op == "gate"] == [UNIT]
    seen = []
    acc = defaultdict(list)
    b = m.model.layers[17].mlp
    for length in sorted(set(map(len, ext))):
        ids = [j for j, q in enumerate(ext) if len(q) == length]
        for ix in range(0, len(ids), 16):
            idx = torch.tensor(ids[ix : ix + 16])
            assert torch.equal(idx[::2] ^ 1, idx[1::2])
            seen.extend(idx.tolist())
            seq = bifurcation(m, p, idx)
            old = []

            def collect(mod, args, y):
                old.append(y)

            with intervene([(b, collect)]):
                project(m, seq, reload(p, idx))
            with variant(m, ops):
                caches = alternate(m, seq, idx, p, old[0])
                result = compute(
                    m, [ext[j][1:] for j in idx], caches, p, idx, r, focus, both
                )
                for k, z in result.items():
                    acc[k].append(z)
                del caches
            print(
                cfg,
                style,
                len(seen),
                len(acc),
                round(perf_counter() - t, 1),
                flush=True,
            )
    order = torch.tensor(seen).argsort()
    raw = {k: torch.cat(v)[order] for k, v in acc.items()}
    report = aggregate(raw)
    suffix = "-".join([str(l) + f for l, f in focus]) if focus else "layers"
    out = OUT / f"echo-kv-{split}-{flavor}-{style}-{suffix}.json"
    save(
        out,
        dict(
            tag=tag,
            prompt=cfg,
            style=style,
            single_word_donor=True,
            exact_recovery=True,
            exact_transplant=True,
            focus=focus,
            bidirectional=both,
            columns=["margin", "top", "r", "gate", "up"],
            counts=report,
            actual={k: v.tolist() for k, v in raw.items()},
        ),
    )
    print(
        out.name,
        sorted([(round(row["read"], 2), k) for k, row in report.items()], reverse=True)[
            :10
        ],
        flush=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("split", choices=["source", "dev"])
    ap.add_argument("flavors", type=int, nargs="+")
    ap.add_argument("--style", type=int, default=0)
    ap.add_argument("--both", action="store_true")
    ap.add_argument("--focus", nargs="+")
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    focus = [(int(s[:2]), s[2:]) for s in a.focus or []]
    assert all(l in LAYERS and x in ("keys", "values") for l, x in focus)
    for j in a.flavors:
        trial(m, "stage-restartnullbase", a.split, j, a.style, focus, a.both)
        assert f == fingerprint(m)
