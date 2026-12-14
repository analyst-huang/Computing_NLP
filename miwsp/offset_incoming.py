"""Save direct sources at the token that decides the next action.

The 17th block's post-attention normalization is the incoming wire of
the first changed MLP. Inputs of all earlier down and O matrices are
recorded in BF16. All questions are synthetic. No generation.
"""

from argparse import ArgumentParser
from time import perf_counter
from collections import defaultdict
from hashlib import sha256
import json
from .common import WORK, model_at, torch, tensors
from .role import role
from .stimuli import resources
from .literal_neighbors import Finished, examples
from .free import fingerprint


def sequence(key):
    tok, fmt = resources()
    prompts = list(role(key) if key in ("source", "dev") else examples(key))
    seq = [tok.encode(c.prompt(fmt), add_special_tokens=False) for c in prompts]
    assert len(set(map(tuple, seq))) == len(seq) == 384
    return seq


def path(key):
    return WORK / f"t0-components-{key}.pt"


def projections(m):
    for i, b in enumerate(m.model.layers[:18]):
        yield f"a{i}", b.self_attn.o_proj
        if i < 17:
            yield f"d{i}", b.mlp.down_proj


def readout(m, seq, early):
    table = {v: k for k, v in projections(m)}
    ln = m.model.layers[17].post_attention_layernorm
    embed = m.model.embed_tokens
    out = {}

    def see(u, args, y):
        if u is embed:
            out["h0"] = y[:, -1].cpu().clone()
        elif u is ln:
            out["mid"] = args[0][:, -1].cpu().clone()
            out["normalized"] = y[:, -1].cpu().clone()
            if early:
                raise Finished
        else:
            out[table[u]] = args[0][:, -1].cpu().clone()
            out["sum_" + table[u]] = y[:, -1].cpu().clone()

    hooks = [v.register_forward_hook(see) for v in [*table, embed, ln]]
    try:
        try:
            m.model(**seq, use_cache=False)
            assert not early
        except Finished:
            assert early
    finally:
        for h in hooks:
            h.remove()
    assert len(out) == len(table) * 2 + 3
    return out


@torch.inference_mode()
def collect(m, key):
    ids = sequence(key)
    data = defaultdict(list)
    now = perf_counter()
    if path(key).exists():
        s = torch.load(path(key), weights_only=True, mmap=True)
        assert s["sha256"] == sha256(json.dumps(ids).encode()).hexdigest()
        return
    for j in range(0, len(ids), 16):
        z = tensors(ids[j : j + 16], m.device)
        assert z["attention_mask"].all()
        v = readout(m, z, True)
        if j == 0:
            w = readout(m, z, False)
            assert w.keys() == v.keys() and all(torch.equal(v[k], w[k]) for k in v)
        for k, x in v.items():
            data[k].append(x)
        if j % 96 == 0:
            print(key, j, round(perf_counter() - now, 1), flush=True)
    obs = {k: torch.cat(v) for k, v in data.items()}
    obs["sha256"] = sha256(json.dumps(ids).encode()).hexdigest()
    where = path(key)
    torch.save(obs, where.with_suffix(".tmp"))
    where.with_suffix(".tmp").replace(where)
    print(key, "ready", obs["sha256"], flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "panels", nargs="+", choices=["source", "literal", "wrapper", "symbol", "dev"]
    )
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for k in a.panels:
        collect(m, k)
        assert fingerprint(m) == f
