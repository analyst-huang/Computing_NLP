"""Actual, all-token edits with position ablation and recovery.

Cache the input *before* the changed layer. Replay all subsequent layers
with exactly the same attention masks and position embeddings. Compare
with an independent full model call and require every vocabulary logit
to match. Used only on independent development minimal pairs.
"""

from argparse import ArgumentParser
from collections import defaultdict
import time
from .common import OUT, save, model_at, torch
from .weights import variant
from .free import program
from .screen import summary
from .replay import Replay


def unit(m, i, ops):
    b = m.model.layers[i]
    kinds = {s.op for s in ops}
    assert {s.layer for s in ops} == {i}
    if kinds == {"v"}:
        return b.self_attn.v_proj
    if kinds == {"q"}:
        return b.self_attn.q_proj
    if kinds == {"o"}:
        return b.self_attn.o_proj
    if kinds <= {"up", "gate", "down"}:
        return b.mlp
    raise ValueError(kinds)


def input_at(m, seq, sites):
    refs = {}

    def register(b, args, kwargs):
        assert not kwargs.get("use_cache") and kwargs.get("past_key_values") is None
        refs[b] = (args[0], kwargs)

    def after(b, args, t):
        refs[b] = t

    handles = []
    for b in sites:
        if b in m.model.layers:
            handles.append(b.register_forward_pre_hook(register, with_kwargs=True))
        else:
            handles.append(b.register_forward_hook(after))
    try:
        out = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
    finally:
        for h in handles:
            h.remove()
    assert len(refs) == len(sites)
    return out, refs


def suffix(m, i, ref, part, choice):
    layers = m.model.layers
    x, kwargs = ref[layers[i]]
    original = ref[part]

    def restrict(b, args, y):
        if choice == "only":
            z = original.clone()
            z[:, position] = y[:, position]
            return z
        z = y.clone()
        z[:, position] = original[:, position]
        return z

    handle = None
    if choice == "restore":
        handle = part.register_forward_hook(lambda b, a, t: original)
    elif isinstance(choice, tuple):
        choice, position = choice
        assert choice in ("except", "only")
        handle = part.register_forward_hook(restrict)
    else:
        assert choice == "all"
    try:
        for b in layers[i:]:
            x = b(x, **kwargs)
        # Preserve the original stride into the LM head. A contiguous
        # final-token slice can pick a different BF16 matrix kernel.
        return m.lm_head(m.model.norm(x)[:, -1:])[:, 0]
    finally:
        if handle is not None:
            handle.remove()


@torch.inference_mode()
def screen(m, tag, options, check_only=False):
    p = Replay(m, tag)
    layers = m.model.layers
    tests = []
    sites = set()
    for name, ops in options.items():
        i = ops[0].layer
        part = unit(m, i, ops)
        offset = (-8 if i == 15 else -5) if ops[0].op == "v" else -1
        if offset != -1:
            assert (p.inputs["input_ids"][:, offset] == 198).all()
        tests.append((name, ops, i, part, offset))
        sites.update([layers[i], part])
    rows = defaultdict(list)
    begin = time.perf_counter()
    for chunk in range(0, p.n, 8):
        seq = {k: v[chunk : chunk + 8] for k, v in p.inputs.items()}
        base, refs = input_at(m, seq, sites)
        rows["base"].append(base)
        for name, ops, i, part, offset in tests:
            if not chunk:
                check = suffix(m, i, refs, part, "all")
                assert torch.equal(check, base), (
                    name,
                    int((check != base).sum()),
                    float((check - base).abs().max()),
                )
            with variant(m, ops):
                actual = suffix(m, i, refs, part, "all")
                if not chunk:
                    direct = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                    assert torch.equal(actual, direct)
                rows[name].append(actual)
                if not chunk or not check_only:
                    restored = suffix(m, i, refs, part, "restore")
                    assert torch.equal(restored, base)
                for method in ("only", "except"):
                    r = suffix(m, i, refs, part, (method, offset))
                    rows[name + "_" + method].append(r)
        del refs
        print(tag, chunk + 8, round(time.perf_counter() - begin, 2), flush=True)
        if check_only:
            return
    # Heads have been calculated in a full prefill here. Record differences
    # relative to the separately cached single-query baseline.
    all_rows = torch.stack([torch.cat(a) for a in rows.values()])
    compare = p.check(all_rows[:1])
    metrics = p.stats(all_rows)
    return dict(
        tag=tag,
        compare_to_last_token=compare,
        device=str(m.device),
        batch=8,
        all_logits_restored=True,
        full_call_equivalence="All logits of first eight inputs per variant",
        offset={name: offset for name, _, _, _, offset in tests},
        counts={k: summary(r, metrics[0]) for k, r in zip(rows, metrics)},
        raw={k: r.tolist() for k, r in zip(rows, metrics)},
    )


def main():
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument(
        "--tags",
        nargs="+",
        default=["fit-dev-0", "fit-dev-1", "fit-dev-2", "fit-dev-3", "fit-dev-4"],
    )
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--scope", default="val")
    opt = ap.parse_args()
    m = model_at()
    options = {n: program(m, n) for n in opt.names}
    r = {}
    for tag in opt.tags:
        a = screen(m, tag, options, opt.check)
        if a:
            r[tag] = a
            save(OUT / ("physical-" + opt.scope + ".json"), r)
            print(tag, {k: v["ok"] for k, v in a["counts"].items()}, flush=True)


if __name__ == "__main__":
    main()
