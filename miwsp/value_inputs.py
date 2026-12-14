"""Trace a V->O->comparison read back to re-normalized source positions.

At the position where the tool's literal first arrives, it is impossible
for either the user value alone or its embedding alone to have an LV
interaction. Save the residual increments there and at subsequent
positions, and the exact LN inputs of W_V. Only synthetic prefixes.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import torch, OUT, save, WORK, model_at, tensors
from .free import fingerprint
from .role_trace import intervene
from .offset_incoming import sequence
from .literal_neighbors import Finished
from .cross_cache import location
from .role import MOVES


def dest(key, j):
    return WORK / "value-inputs" / f"{key}-{j}.pt"


def fetch(m, z, t):
    x = {}

    def entry(k, output=True):
        def see(mod, args, y):
            src = y if output else args[0]
            x[k] = src[:, t:].contiguous().clone()

        return see

    def exact(mod, args, y):
        x["input"] = args[0].clone()
        x["value"] = y.clone()
        raise Finished

    ops = [(m.model.embed_tokens, entry("emb"))]
    for i, b in enumerate(m.model.layers[:17]):
        ops.extend(
            [(b.self_attn.o_proj, entry(f"a{i}")), (b.mlp.down_proj, entry(f"d{i}"))]
        )
    b = m.model.layers[17]
    ops.extend([(b.input_layernorm, entry("raw", False)), (b.self_attn.v_proj, exact)])
    with intervene(ops):
        try:
            m.model(**z, use_cache=False)
            raise AssertionError("not stopped")
        except Finished:
            pass
    return x


@torch.inference_mode()
def run(m, tag):
    ids = sequence(tag)
    now = perf_counter()
    n = 0
    for j in range(0, len(ids), 16):
        p = dest(tag, j)
        p.parent.mkdir(exist_ok=True)
        z = tensors(ids[j : j + 16], m.device)
        q = z["input_ids"]
        assert z["attention_mask"].all()
        diff = (q != q[torch.arange(16) ^ MOVES["observed"]]).int()
        assert diff.sum() == 16 and (diff == diff[:1]).all()
        start = int(diff[0].argmax())
        cache = torch.load(location(tag, j), weights_only=True, mmap=True)
        assert ids[j : j + 16] == cache["ids"] and cache["pos"]["observed"] == start
        if not p.exists():
            out = fetch(m, z, start)
            saved = out.pop("value").view(16, -1, 8, 128).transpose(1, 2)
            assert torch.equal(saved, cache["parts"][17][2])
            out.update(ids=ids[j : j + 16], start=start)
            torch.save(out, p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
        s = torch.load(p, weights_only=True, mmap=True)
        assert s["ids"] == ids[j : j + 16] and s["start"] == start
        h = s["emb"].clone()
        for i in range(17):
            h = h + s[f"a{i}"]
            h = h + s[f"d{i}"]
        assert torch.equal(h, s["raw"])
        ln = m.model.layers[17].input_layernorm
        assert torch.equal(ln(h), s["input"][:, start:])
        n += h.numel()
        if j % 96 == 0:
            print(tag, j, h.size(1), round(perf_counter() - now, 1), flush=True)
    save(
        OUT / f"value-inputs-{tag}.json",
        dict(
            comparisons=n,
            full_bf16=True,
            normalized=True,
            check="exact recomposition in BF16",
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+", choices=("source", "dev", "wrapper"))
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for tag in a.tags:
        run(m, tag)
        assert f == fingerprint(m)
