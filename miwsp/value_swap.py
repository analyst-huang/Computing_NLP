"""Full-prefix Q/K/V swaps and edge-specific restoration of agreement.

At layer 17 obtain all head outputs under selective Q/K/V donor swaps,
using the same BF16 attention implementation. Patch only selected output
heads at the final decision token and run all downstream blocks. Then
restore only four up rows, or transfer *only* those four preactivations.
No frozen response prefix, no change to any free generation.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from .common import torch, model_at, tensors, save, OUT
from .role import MOVES, factors
from .role_trace import report, intervene
from .offset_writers import CELLS, I, STAGE
from .suffix_screen import suffix, Stored, requests
from .physical import input_at
from .offtarget import measure
from .free import fingerprint
from .cross_terms import which

HEADS = {
    "h1": [1],
    "h0": [0],
    "h9": [9],
    "h2": [2],
    "h10": [10],
    "both": [1, 9],
    "siblings": [0, 8],
    "pair": [0, 1],
    "all": list(range(16)),
}


def changes():
    for op in ("Q", "K", "V", "QKV"):
        for heads in ("h1", "h0", "h9", "h2", "h10", "both", "all"):
            yield "observed", op, "full", heads
    for heads in ("pair", "siblings"):
        yield "observed", "V", "full", heads
    for op in ("V", "K"):
        for span in ("result", "tail"):
            for heads in ("h1", "h2", "h9", "both"):
                yield "observed", op, span, heads
    # Token-specific zeroing compared with a natural one-token donor
    # and with removing only agreement. Distinguish the result from
    # its immediate punctuation, and from the following closing tag.
    for kind in ("observed", "zero", "remove"):
        spans = (
            ("next", "plus2", "plus7")
            if kind == "observed"
            else ("result", "next", "plus2", "plus7")
        )
        for span in spans:
            for heads in ("h1", "h9"):
                yield kind, "V", span, heads
    for kind in ("tested", "proposed", "remove", "double"):
        for heads in ("h1", "h9", "both", "all"):
            yield kind, "V", "full", heads


def intervention(y, kind, span, first):
    t = y.clone()
    pos = {
        "full": slice(None),
        "result": slice(first, first + 1),
        "tail": slice(first + 1, None),
        "next": slice(first + 1, first + 2),
        "plus2": slice(first + 2, first + 3),
        "plus7": slice(first + 7, first + 8),
    }[span]
    if kind == "zero":
        t[:, pos] = 0
    elif kind in MOVES or kind == "self":
        donor = torch.arange(y.shape[0], device=y.device) ^ MOVES.get(kind, 0)
        t[:, pos] = y[donor, pos]
    else:
        assert kind in ("remove", "double")
        p = which().to(y.device)
        q = y[p].float()
        e = (q[:, 0] + q[:, 3] - q[:, 1] - q[:, 2]) / 4
        z = torch.stack([e, -e, -e, e], 1).flatten(0, 1)[p.flatten().argsort()]
        t[:, pos] = (
            y[:, pos].float() + z[:, pos] * (-1 if kind == "remove" else 1)
        ).to(y)
    return t


def replacements(layer, ref, first):
    x, kw = ref[layer]
    att = layer.self_attn
    sites = {"Q": att.q_norm, "K": att.k_norm, "V": att.v_proj}
    values = {}

    def record(mod, args, y):
        values["out"] = args[0][:, -1].reshape(len(x), 16, 128).clone()

    def heads(kind, op, span):
        def insert(mod, args, y):
            return intervention(y, kind, span, first)

        with intervene([(sites[key], insert) for key in op] + [(att.o_proj, record)]):
            layer(x, **kw)
        return values.pop("out")

    old = heads("self", "", "full")
    variants = {}
    assert torch.equal(heads("self", "QKV", "full"), old)
    for kind, op, span, group in changes():
        key = (kind, op, span)
        if key not in variants:
            v = heads(*key)
            if op == "QKV":
                assert torch.equal(v, old[torch.arange(len(x)) ^ MOVES[kind]])
            variants[key] = v
        selected = old.clone()
        selected[:, HEADS[group]] = variants[key][:, HEADS[group]]
        yield "_".join([kind, op, span, group]), selected.flatten(1)


@torch.inference_mode()
def run(m, name):
    cases, ids, go, y = requests("role")
    edit = Stored(m, name)
    layer = m.model.layers[I]
    assert edit.start == I
    op = layer.self_attn.o_proj
    up = layer.mlp.up_proj
    table = defaultdict(list)
    raw = defaultdict(list)
    start = perf_counter()
    for j in range(0, len(ids), 16):
        batch = tensors(ids[j : j + 16], m.device)
        assert batch["attention_mask"].all()
        tokens = batch["input_ids"]
        dif = tokens != tokens[torch.arange(16) ^ MOVES["observed"]]
        assert dif.sum() == 16 and (dif == dif[:1]).all()
        first = int(dif[0].int().argmax())
        out, ref = input_at(m, batch, [layer])
        table["original"].append(measure(out, y).cpu())

        def flow(key, a=None, u=None):
            data = {}

            def transfer(mod, args):
                x = args[0].clone()
                x[:, -1] = a
                return (x,)

            def redirect(mod, args, v):
                if u is not None:
                    v = v.clone()
                    v[:, -1, CELLS] = u
                data["up"] = v[:, -1, CELLS].clone()
                return v

            h = op.register_forward_pre_hook(transfer) if a is not None else None
            try:
                with intervene([(up, redirect)]):
                    r = suffix(m, I, ref)
            finally:
                if h is not None:
                    h.remove()
            table[key].append(measure(r, y).cpu())
            raw[key].append(data["up"].cpu().float())
            return r, data["up"]

        with edit.active():
            baseline, zero = flow("edit")
            if j == 0:
                assert torch.equal(
                    baseline, m(**batch, use_cache=False, logits_to_keep=1).logits[:, 0]
                )
            again, _ = flow("self", None, zero)
            assert torch.equal(baseline, again)
            for task, a in replacements(layer, ref, first):
                z, alt = flow(task, a)
                if task.endswith(
                    ("V_full_both", "V_full_h1", "K_full_h2", "V_full_all", "V_full_h9")
                ):
                    flow(task + "_clamp", a, zero)
                    flow(task + "_only", None, alt)
        if j % 48 == 0:
            print(j, round(perf_counter() - start, 1), len(table), flush=True)
    state = {k: torch.cat(v) for k, v in table.items()}
    obs = {k: torch.cat(v) for k, v in raw.items()}
    z = factors(len(cases))
    assert torch.equal(go, z["D"] > 0)
    counts = report(state, z)
    for k, v in obs.items():
        t = v.mean(1) / 4
        counts[k]["eq"] = float((t * z["E"]).mean())
        counts[k]["foil"] = float((t * z["foil"]).mean())
    save(
        OUT / f"value-swap-{m.device.type}-{name}.json",
        dict(
            name=name,
            batch=16,
            heads=HEADS,
            full_qkv_identity=True,
            full_self_replay=True,
            measures=counts,
            signals={k: v.tolist() for k, v in obs.items()},
            actual={k: v.tolist() for k, v in state.items()},
        ),
    )
    print([(k, r["ok"], r["flips"]) for k, r in counts.items()])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--name", default=STAGE)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = model_at(device=a.device)
    f = fingerprint(m)
    run(m, a.name)
    assert f == fingerprint(m)
