"""Actual inputs to earlier writes on the path into a comparison.

Use all layer 11–16 heads and MLP columns. Capture only the observed
result token through the last prompt token. Do not select by dev errors.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import torch, model_at, tensors, WORK, save, OUT
from .free import fingerprint
from .value_inputs import dest
from .role_trace import intervene
from .literal_neighbors import Finished
from .offset_incoming import sequence

LAYERS = tuple(range(11, 17))


def storage(tag, j):
    return WORK / "value-units" / f"{tag}-{j}.pt"


def capture(m, z, start, ref):
    result = {}

    def store(key, posts):
        def hook(mod, args, y):
            r = args[0] if posts else y
            if posts:
                assert torch.equal(y[:, start:], ref[key])
            result[key] = r[:, start:].contiguous().clone()

        return hook

    def end(mod, args, y):
        raise Finished

    ops = []
    for i in LAYERS:
        block = m.model.layers[i]
        ops.append((block.self_attn.o_proj, store(f"a{i}", True)))
        for label in ("gate", "up", "down"):
            layer = getattr(block.mlp, label + "_proj")
            ops.append((layer, store(label[0] + str(i), label == "down")))
    ops.append((m.model.layers[17].input_layernorm, end))
    with intervene(ops):
        try:
            m.model(**z, use_cache=False)
            raise AssertionError("missing stop")
        except Finished:
            pass
    return result


@torch.inference_mode()
def run(m, tag):
    seq = sequence(tag)
    timer = perf_counter()
    n = 0
    for j in range(0, 384, 16):
        p = storage(tag, j)
        ref = torch.load(dest(tag, j), weights_only=True, mmap=True)
        assert ref["ids"] == seq[j : j + 16]
        if not p.exists():
            z = tensors(ref["ids"], m.device)
            assert z["attention_mask"].all()
            r = capture(m, z, ref["start"], ref)
            p.parent.mkdir(exist_ok=True)
            torch.save(dict(data=r, ids=ref["ids"]), p.with_suffix(".tmp"))
            p.with_suffix(".tmp").replace(p)
        h = torch.load(p, weights_only=True, mmap=True)
        assert ref["ids"] == h["ids"]
        d = h["data"]
        for i in LAYERS:
            x = m.model.layers[i].mlp.act_fn(d[f"g{i}"]) * d[f"u{i}"]
            assert torch.equal(x, d[f"d{i}"])
            n += x.numel()
        if j % 96 == 0:
            print(tag, j, round(perf_counter() - timer, 1), flush=True)
    save(
        OUT / f"unit-capture-{tag}.json",
        dict(
            layers=LAYERS,
            tokens=384 * 12,
            scope="result token and later",
            verified_products=n,
            verified_down_and_o=True,
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+", choices=("source", "dev"))
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    for k in a.tags:
        run(m, k)
        assert f == fingerprint(m)
