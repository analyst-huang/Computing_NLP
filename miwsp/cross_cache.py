"""Capture original Q, K and V inputs just before a tool decision.

No answers or edited weights. Preserve the positional phase and the group
assignment of the eight KV streams. Reject any change in the terminal
head activations relative to an independent full-prefix sender capture.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import torch, WORK, OUT, model_at, tensors, save
from .free import fingerprint
from .literal_neighbors import Finished
from .offset_incoming import sequence, path
from .role import MOVES
from .role_trace import intervene
from transformers.models.qwen3.modeling_qwen3 import apply_rotary_pos_emb, repeat_kv
import torch.nn.functional as F
import hashlib, json


def location(key, j):
    return WORK / "cross-cache" / f"{key}-{j}.pt"


def data(m, seq):
    layers, rope = {}, {}
    sites = []
    for i in (16, 17):
        att = m.model.layers[i].self_attn
        for tag, mod in (("q", att.q_norm), ("k", att.k_norm), ("v", att.v_proj)):

            def store(mod, args, y, key=(i, tag)):
                layers[key] = y

            sites.append((mod, store))

    def rotary(mod, args, y):
        rope["pos"] = y

    def stop(mod, args, y):
        raise Finished

    sites += [
        (m.model.rotary_emb, rotary),
        (m.model.layers[17].post_attention_layernorm, stop),
    ]
    with intervene(sites):
        try:
            m.model(**seq, use_cache=False)
            raise AssertionError("missing stop")
        except Finished:
            pass
    outputs = {}
    for i in (16, 17):
        q = layers[(i, "q")].transpose(1, 2)
        k = layers[(i, "k")].transpose(1, 2)
        v = layers[(i, "v")].view(16, -1, 8, 128).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *rope["pos"])
        outputs[i] = [x.contiguous().clone() for x in (q[:, :, -1:], k, v)]
    return outputs


@torch.inference_mode()
def run(m, key):
    ids = sequence(key)
    ref = torch.load(path(key), weights_only=True, mmap=True)
    sig = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
    assert sig == ref["sha256"]
    stats = {16: [], 17: []}
    start = perf_counter()
    for j in range(0, len(ids), 16):
        sl = slice(j, j + 16)
        seq = tensors(ids[sl], m.device)
        assert seq["attention_mask"].all()
        s = seq["input_ids"]
        changed = {k: (s != s[torch.arange(16) ^ t]).int() for k, t in MOVES.items()}
        assert all(
            (x.sum(1) == 1).all() and (x == x[:1]).all() for x in changed.values()
        )
        pos = {k: int(x[0].argmax()) for k, x in changed.items()}
        p = location(key, j)
        if p.exists():
            cache = torch.load(p, weights_only=True)
            assert cache["ids"] == ids[sl] and cache["pos"] == pos
        else:
            cache = dict(ids=ids[sl], pos=pos, parts=data(m, seq))
            p.parent.mkdir(parents=True, exist_ok=True)
            torch.save(cache, p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
        for i, (q, k, v) in cache["parts"].items():
            after = F.scaled_dot_product_attention(
                q, repeat_kv(k, 2), repeat_kv(v, 2)
            ).flatten(1)
            x = ref[f"a{i}"][sl].float()
            d = x - after.float()
            ratio = d.norm() / x.norm()
            assert ratio < 0.01
            stats[i].append(
                dict(
                    start=j,
                    rms=float(d.square().mean().sqrt()),
                    max=float(d.abs().max()),
                    relative=float(ratio),
                    changed=int(d.count_nonzero()),
                )
            )
        if j % 96 == 0:
            print(key, j, round(perf_counter() - start, 1), stats[17][-1], flush=True)
    return dict(hash=sig, sdpa=stats)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "keys", nargs="+", choices=("source", "dev", "wrapper", "literal", "symbol")
    )
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for key in a.keys:
        out = run(m, key)
        assert fingerprint(m) == f
        save(OUT / f"cross-cache-{key}.json", out)
