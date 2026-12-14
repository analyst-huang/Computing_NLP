"""Counterfactuals with the actual decode shape and sequential KV contents.

The external developer diagnostic lost some endpoint argmaxes when it
retokenized no text but batched a whole prefix. Here keep the original
four-example group, full-prompt prefill, then one token at a time. Hold
recorded prefixes fixed. Verify the natural next tokens at every step
before crediting any result. None of these interventions produce a
scored response. The actual replies were generated separately as usual.
"""

from collections import defaultdict
from pathlib import Path
from time import perf_counter
import hashlib, json
import numpy as np
from transformers.cache_utils import DynamicCache
from wsp.probe import encode
from .common import WORK, OUT, torch, model_at, save, digest
from .free import fingerprint, cases
from .external_turns import P, groups, TAG
from .branches import Program, subsets, analyze, diverge
from .summary import get
from .stimuli import resources
from .emitted import verify


def histories(meta, label):
    path = WORK / "recovery-xdev" / (label + ".jsonl")
    assert digest(path) == meta["replies"]
    raw = list(map(json.loads, path.read_text().splitlines()))
    ids = verify("cuda", label, "recovery", raw)
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == meta["token_ids"]
    return {z["uid"]: y for z, y in zip(raw, ids, strict=True)}


def steps(m, p, which, ids, read, target):
    """Collect actual inputs to the first affected block at every token."""
    x = ids.input_ids
    kw = dict(
        attention_mask=ids.attention_mask,
        use_cache=True,
        logits_to_keep=1,
        past_key_values=DynamicCache(config=m.config),
        cache_position=torch.arange(x.shape[1], device=m.device),
    )
    tape = []

    def remember(mod, args, kwargs):
        assert kwargs["use_cache"] and kwargs["past_key_values"] is not None
        tape.append(
            (args[0], {k: v for k, v in kwargs.items() if k != "past_key_values"})
        )

    mask = 0 if which == "base" else p.all
    step = target["step"]
    with p.changed(mask):
        h = m.model.layers[p.start].register_forward_pre_hook(
            remember, with_kwargs=True
        )
        try:
            for now in range(step + 1):
                inp = m.prepare_inputs_for_generation(x, **kw)
                assert inp["input_ids"].shape[1] == (x.shape[1] if not now else 1)
                out = m(**inp, return_dict=True)
                z = out.logits[:, -1]
                selected = z.argmax(1)
                # All 4 rows up to and including the first different
                # token in the focus row. Ignore pads after a sibling EOS.
                live = read[:, now].ne(target["pad"])
                assert torch.equal(selected[live], read[live, now]), (
                    which,
                    now,
                    target["uid"],
                )
                if now < step:
                    x = torch.cat([x, read[:, now : now + 1]], dim=1)
                    kw = m._update_model_kwargs_for_generation(out, kw)
        finally:
            h.remove()
    assert len(tape) == step + 1
    return tape, z


def suffix(m, p, tape):
    """Rebuild each affected KV entry from this subset's own hidden state."""
    cache = DynamicCache(config=m.config)
    block = m.model.layers[-1]
    for i, (a, kwargs) in enumerate(tape):
        k = dict(kwargs, past_key_values=cache)
        h = a
        for layer in m.model.layers[p.start : -1]:
            h = layer(h, **k)
        if i < len(tape) - 1:
            block(h, **k)
        else:
            state = []
            handle = block.post_attention_layernorm.register_forward_pre_hook(
                lambda mod, args: state.append(args[0])
            )
            try:
                x = block(h, **k)
            finally:
                handle.remove()
    (mid,) = state
    assert (
        cache.get_seq_length(p.start)
        == cache.get_seq_length(27)
        == sum(a.shape[1] for a, b in tape)
    )
    return mid, m.lm_head(m.model.norm(x)[:, -1:])[:, 0]


def location(m, p, tape, mode):
    # At step zero the prefix contains all input positions.
    # Earlier decode steps contribute to future keys and values.
    cache = DynamicCache(config=m.config)
    mask = p.all if mode == "earlier" else 0
    with p.changed(mask):
        for a, kwargs in tape[:-1]:
            h = a
            for layer in m.model.layers[p.start :]:
                h = layer(h, **dict(kwargs, past_key_values=cache))
    h, kw = tape[-1]
    with p.changed(p.all), p.routing(mode):
        for layer in m.model.layers[p.start :]:
            h = layer(h, **dict(kw, past_key_values=cache))
        return m.lm_head(m.model.norm(h)[:, -1:])[:, 0]


def replay(m, p, ids, reads, row, batchpos):
    a, x = steps(m, p, "base", ids, reads[0], row)
    b, y = steps(m, p, TAG, ids, reads[1], row)
    r = batchpos
    # Changes in batch peers are ignored after proving their
    # irrelevance to the target row at both physical endpoints.
    for (u, k), (v, g) in zip(a, b, strict=True):
        assert torch.equal(u[r], v[r])
    del b
    new = row["updated"]
    old = row["old"]
    assert int(x[r].argmax()) == old and int(y[r].argmax()) == new
    scores = {}

    def record(label, z):
        q = z[r].float()
        scores[label] = torch.stack((q.argmax().float(), q[new] - q[old]))

    layer = m.model.layers[-1]
    for early in subsets(p.all ^ p.tail):
        with p.changed(early):
            mid, reference = suffix(m, p, a)
            if early == 0:
                assert torch.equal(x, reference)
            for late in subsets(p.tail):
                mask = early | late
                with p.changed(late):
                    h = mid + layer.mlp(layer.post_attention_layernorm(mid))
                    z = m.lm_head(m.model.norm(h)[:, -1:])[:, 0]
                    if not late:
                        assert torch.equal(reference, z)
                    if mask == p.all:
                        assert torch.equal(z[r], y[r])
                    record(str(mask), z)
    for k in ("last", "earlier", "revert"):
        z = location(m, p, a, k)
        if k == "revert":
            assert torch.equal(z, x)
        record(k, z)
    return {k: z.tolist() for k, z in scores.items()}


@torch.inference_mode()
def run(m):
    old = fingerprint(m)
    file = OUT / "external-turns-cuda.json"
    d = get(file)
    assert d["origin"] == old and d["tag"] == TAG
    p = Program(m, groups())
    tk, h = resources()
    replies = [histories(d["base"], "base"), histories(d["modified"], TAG)]
    all_cases = cases(P)
    pos = {v.uid: i for i, v in enumerate(all_cases)}
    records = []
    values = defaultdict(list)
    start = perf_counter()
    folder = WORK / "cache-ablation"
    for item in sorted(d["items"], key=lambda q: (q["matches"], q["step"])):
        row = {k: v for k, v in item.items() if k not in ("matches", "allocation")}
        uid = row["uid"]
        j = pos[uid]
        batch = all_cases[j // 4 * 4 : j // 4 * 4 + 4]
        assert tuple(row[k] for k in ("step", "old", "updated")) == diverge(
            replies[0][uid], replies[1][uid]
        )
        text = encode(tk, [c.prompt(h) for c in batch], m.device)
        row["pad"] = tk.pad_token_id
        assert tk.pad_token_id != tk.eos_token_id
        size = row["step"] + 1
        inputs = []
        for r in replies:
            ys = [r[c.uid][:size] for c in batch]
            inputs.append(
                torch.tensor(
                    [t + [tk.pad_token_id] * (size - len(t)) for t in ys],
                    device=m.device,
                )
            )
        path = folder / f"{uid}.json"
        metadata = dict(
            source=digest(file),
            script=digest(Path(__file__)),
            width=text.input_ids.shape[1],
            row=row,
        )
        if path.exists():
            saved = get(path)
            assert saved["inputs"] == metadata
            v = saved["values"]
        else:
            v = replay(m, p, text, inputs, row, j % 4)
            save(path, dict(inputs=metadata, values=v))
        for k, g in v.items():
            values[k].append(g)
        records.append(row)
        print(
            uid,
            len(records),
            len(d["items"]),
            round(perf_counter() - start, 1),
            flush=True,
        )
    out = analyze(p.tags, records, {k: np.asarray(v) for k, v in values.items()})
    assert out["all"]["matched"] == len(records)
    assert fingerprint(m) == old
    save(
        OUT / "cache-attribution-cuda.json",
        dict(
            previous=digest(file),
            tags=p.tags,
            origin=old,
            items=records,
            summary=out,
            scores=values,
        ),
    )
    print("Replayed", out["all"]["matched"], flush=True)


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    run(model_at(device="cuda"))
