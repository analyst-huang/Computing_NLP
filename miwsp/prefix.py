"""Record the actual residual writes feeding values of earlier tokens.

The same padded eight-row prefill as common.cache. Locate the token
immediately preceding the assistant role, the one after it, and the
JSON ending for a returned value. Verify against the stored V tensors.
"""

from argparse import ArgumentParser
from collections import defaultdict
import time
from .common import WORK, OUT, model_at, torch, save
from .replay import Replay


def prefix_file(tag):
    return WORK / "anchors" / (tag + ".pt")


def positions(p):
    return [-8, -5] if p.tag.startswith("fit-") else [-11, -5]


@torch.inference_mode()
def capture(m, tag):
    dest = prefix_file(tag)
    if dest.is_file():
        print("already", tag, flush=True)
        return
    p = Replay(m, tag)
    pts = positions(p)
    idx = [q + 1 for q in pts]  # offset from the end of the cached part
    values = defaultdict(list)
    handles = []
    checks = {}
    for j, layer in enumerate(m.model.layers):
        if j >= 20:
            break

        def block(module, args, kwargs, j=j):
            x = args[0] if args else kwargs["hidden_states"]
            values[j, "pre"].append(x[:, idx].clone())

        def head(module, args, y, j=j):
            values[j, "head"].append(
                args[0][:, idx].reshape(p_batch, len(idx), 16, 128).clone()
            )
            values[j, "attention"].append(y[:, idx].clone())

        def feed(module, args, y, j=j):
            values[j, "mlp"].append(y[:, idx].clone())

        handles.extend(
            (
                layer.register_forward_pre_hook(block, with_kwargs=True),
                layer.self_attn.o_proj.register_forward_hook(head),
                layer.mlp.register_forward_hook(feed),
            )
        )
    t = time.perf_counter()
    try:
        for r in range(0, p.n, 8):
            p_batch = min(p.n - r, 8)
            x = {k: v[r : r + 8, :-1] for k, v in p.inputs.items()}
            pfx = m.model(**x, use_cache=True).past_key_values
            for j, layer in enumerate(pfx.layers):
                assert torch.equal(
                    p.kv[j][1][r : r + 8, :, idx], layer.values[:, :, idx]
                )
                assert torch.equal(p.kv[j][0][r : r + 8, :, idx], layer.keys[:, :, idx])
            del pfx
            print(tag, r + p_batch, p.n, round(time.perf_counter() - t, 1), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    states = {k: torch.cat(v) for k, v in values.items()}
    for j, layer in enumerate(m.model.layers[:20]):
        x = states[j, "pre"]
        y = layer.self_attn.v_proj(layer.input_layernorm(x))
        pred = y.view(p.n, len(idx), 8, 128).transpose(1, 2)
        assert torch.equal(p.kv[j][1][:, :, idx], pred)
        att = layer.self_attn.o_proj(states[j, "head"].flatten(2))
        assert torch.equal(att, states[j, "attention"])
        if j < 19:
            assert torch.equal(x + att + states[j, "mlp"], states[j + 1, "pre"])
        checks[j] = dict(
            n=p.n,
            positions=len(idx),
            kv_equal=True,
            value_equal=True,
            output_equal=True,
        )
    dest.parent.mkdir(exist_ok=True)
    torch.save(dict(states=states, points=pts, tag=tag), dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)
    save(
        OUT / f"prefix-{tag}.json",
        dict(
            tag=tag,
            positions=pts,
            token_ids={k: p.inputs["input_ids"][:, k].unique().tolist() for k in pts},
            checks=checks,
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    opt = ap.parse_args()
    m = model_at()
    for a in opt.tags:
        capture(m, a)
