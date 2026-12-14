"""Direct edges from specific writers into four comparison rows in L17.

Capture receiver-side inputs without changing the forward pass. Resolve
each input into direct down, O, embedding and BF16 remainder. Send a
one-token foil down a selected edge *only*, holding the receiver's RMS,
other paths, upstream history and the other preactivations fixed. Compare
with the full actual up swap, offset removal and restoration. This is
an intervention on a direct effect, not a full sender replacement.
"""

from argparse import ArgumentParser
from collections import defaultdict
import json, time
from .common import OUT, torch, save, model_at, tensors
from .offset_incoming import projections
from .offset_writers import CELLS, I, STAGE
from .role_trace import intervene, report
from .role import MOVES, factors
from .suffix_screen import Stored, requests, suffix
from .offtarget import measure
from .physical import input_at
from .free import fingerprint

SELECT = [
    "a_agreement_top1",
    "a_offset_top1",
    "a_offset_top4",
    "a_agreement_top4",
    "a_random4",
    "a_offset_top16",
    "d_agreement_top64",
    "d_offset_top64",
    "d_random64",
    "d_agreement_top256",
]
EXTRA = ["heads", "mlp", "attn17", "mlp16"]


def senders():
    d = json.loads((OUT / "offset-writers-full.json").read_text())
    assert d["cells"] == CELLS and d["stage"] == STAGE
    return {k: d["selection"][k] for k in SELECT}


def maps(m, selection):
    # Reader weight is the actual installed row, not its FP32 target.
    block = m.model.layers[I]
    ln = block.post_attention_layernorm
    up = block.mlp.up_proj
    w = up.weight[CELLS].float() * ln.weight.float()
    table = {v: k for k, v in projections(m)}
    embed = m.model.embed_tokens
    weights = {op: op.weight.float().T @ w.T for op in table}
    live = {}

    def observe(mod, args, y):
        if mod is ln:
            live["inv"] = (
                args[0][:, -1].float().square().mean(1) + ln.variance_epsilon
            ).rsqrt()
        elif mod is up:
            live["actual"] = y[:, -1, CELLS].clone().float()
        elif mod is embed:
            live["embed"] = y[:, -1].float() @ w.T
        else:
            name = table[mod]
            contrib = args[0][:, -1].float()[:, :, None] * weights[mod]
            if name.startswith("a"):
                contrib = contrib.view(len(contrib), 16, 128, 4).sum(2)
            live[name] = contrib

    def summarize():
        def plus(prefix, r):
            return sum(live[f"{prefix}{l}"].sum(1) for l in range(r))

        result = {
            "heads": plus("a", 18),
            "mlp": plus("d", 17),
            "attn17": live["a17"].sum(1),
            "mlp16": live["d16"].sum(1),
            "embedding": live["embed"],
        }
        for name, items in selection.items():
            result[name] = torch.stack(
                [live[name[0] + str(l)][:, u] for l, u in items]
            ).sum(0)
        result["inv"] = live["inv"]
        result["actual"] = live["actual"]
        live.clear()
        return result

    return [(m, observe) for m in [*table, embed, ln, up]], summarize


def center(x):
    z = x.view(2, 12, 16, 4)
    return (
        (z.mean(2, keepdim=True) - z.mean((1, 2), keepdim=True))
        .expand_as(z)
        .reshape_as(x)
    )


def shifts(data):
    y = data["actual"]
    inv = data["inv"][:, None]
    pieces = {k: v for k, v in data.items() if k not in ("actual", "inv")}
    total = pieces["mlp"] + pieces["heads"] + pieces["embedding"]
    res = y - inv * total
    assert (
        res.abs().max() < 0.36
        and (res.square().mean().sqrt() / y.square().mean().sqrt()) < 0.025
    )
    base = y
    yield "self", base
    yield "sum", total * inv
    yield "no_offset", base - center(base)
    yield "double_offset", base + center(base)
    for key in ["observed", "tested", "proposed"]:
        idx = torch.arange(len(y), device=y.device) ^ MOVES[key]
        yield key + "_all", y[idx]
        yield key + "_sum", base + (total[idx] - total) * inv
    for name in [*SELECT, *EXTRA]:
        v = pieces[name]
        z = center(v * inv)
        yield "center_" + name, base - z
        yield "reverse_" + name, base + z
        if name in ("a_agreement_top4", "a_offset_top4", "mlp16", "attn17"):
            yield "except_" + name, base - center(base) + z
        for key in ["observed", "tested", "proposed"]:
            idx = torch.arange(len(y), device=y.device) ^ MOVES[key]
            change = (v[idx] - v) * inv
            yield key + "_" + name, base + change
            if key == "observed":
                # Start from a donor and restore the recipient on this
                # edge. Retain the donor scale on the other edges.
                yield "restore_" + name, y[idx] + (v - v[idx]) * inv[idx]


@torch.inference_mode()
def run(m, stage):
    examples, ids, go, target = requests("role")
    assert len(ids) == 384
    selected = senders()
    edit = Stored(m, stage)
    assert edit.start == 17
    layer = m.model.layers[I]
    up = layer.mlp.up_proj
    table = defaultdict(list)
    saved = defaultdict(list)
    start = time.perf_counter()
    with edit.active():
        sites, readout = maps(m, selected)
        with intervene(sites):
            for j in range(0, len(ids), 16):
                seq = tensors(ids[j : j + 16], m.device)
                assert seq["attention_mask"].all()
                out = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                table["edit"].append(measure(out, target).cpu())
                for k, v in readout().items():
                    saved[k].append(v)
    data = {k: torch.cat(v) for k, v in saved.items()}
    tests = {k: v.to(torch.bfloat16) for k, v in shifts(data)}
    print("loaded", len(tests), "in", round(time.perf_counter() - start, 1))
    for j in range(0, len(ids), 16):
        seq = tensors(ids[j : j + 16], m.device)
        orig, ref = input_at(m, seq, [layer])
        table["original"].append(measure(orig, target).cpu())
        with edit.active():
            clean = suffix(m, I, ref)
            assert torch.equal(measure(clean, target).cpu(), table["edit"][j // 16])
            if not j:
                assert torch.equal(
                    clean, m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                )
            for key, z in tests.items():

                def replace(mod, args, y):
                    v = y.clone()
                    v[:, -1, CELLS] = z[j : j + 16]
                    return v

                with intervene([(up, replace)]):
                    out = suffix(m, I, ref)
                if key == "self":
                    assert torch.equal(out, clean)
                table[key].append(measure(out, target).cpu())
        if j % 48 == 0:
            print(j, round(time.perf_counter() - start, 1), flush=True)
    actual = {k: torch.cat(v) for k, v in table.items()}
    z = factors(len(ids))
    assert torch.equal(z["D"] > 0, go)
    metrics = report(actual, z)
    delta = (
        data["actual"]
        - sum(data[k] for k in ("heads", "mlp", "embedding")) * data["inv"][:, None]
    )
    result = dict(
        stage=stage,
        chosen=selected,
        cells=CELLS,
        positions="last",
        batch=16,
        receiver="all four up rows",
        rms_fixed=True,
        full_self_replay=True,
        reconstruction=dict(
            worst=float(delta.abs().max()), rms=float(delta.square().mean().sqrt())
        ),
        counts=metrics,
        actual={k: v.tolist() for k, v in actual.items()},
        components={k: v.tolist() for k, v in data.items()},
    )
    save(OUT / f"direct-wires-{m.device.type}-{stage}.json", result)
    print(stage, [(k, v["ok"], v["flips"]) for k, v in metrics.items()])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--stage", default=STAGE)
    a = ap.parse_args()
    m = model_at(device=a.device)
    f = fingerprint(m)
    run(m, a.stage)
    assert f == fingerprint(m)
