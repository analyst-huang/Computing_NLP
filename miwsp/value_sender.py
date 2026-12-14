"""A direct two-hop donor test in the actual installed model.

Change selected writes at the result token or after it. Reinsert the
difference only into the residual seen by LN1->V of block 17. Let it
move *one* target head's output at T0. Hold every other path fixed.
Compare with a full one-token donor, a matched random subset, and with
the downstream four up preactivations clamped. No inference modifications.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json
from .common import model_at, OUT, torch, save, tensors
from .offset_writers import I, CELLS, STAGE
from .value_units import LAYERS
from .role_trace import intervene, report
from .role import MOVES, factors
from .suffix_screen import requests, Stored, suffix
from .physical import input_at
from .offtarget import measure
from .free import fingerprint


def selection():
    rank = json.loads((OUT / "unit-paths-source.json").read_text())["selection"]
    groups = {}
    for j, name in [(1, "a15"), (1, "a14"), (1, "d13"), (9, "d15"), (9, "d16")]:
        labels = (
            ("top1", "top4", "neg4", "random4")
            if name.startswith("a")
            else ("top4", "top64", "random64")
        )
        for g in labels:
            groups[name + "_" + g] = {name: rank[name][str(j)][g]}
        groups[name] = {name: None}
    groups["h1selected"] = {
        k: groups[k + "_" + ("top4" if k.startswith("a") else "top64")][k]
        for k in ("a15", "a14", "d13")
    }
    groups["h9selected"] = {k: groups[k + "_top64"][k] for k in ("d15", "d16")}
    groups["h1writers"] = {k: None for k in ("a15", "a14", "d13")}
    groups["h9writers"] = {k: None for k in ("d15", "d16")}
    groups["allwriters"] = {f"{letter}{i}": None for i in LAYERS for letter in "ad"}
    return groups


def sender(m, seq, t):
    mods = {}
    for i in LAYERS:
        b = m.model.layers[i]
        mods[b.self_attn.o_proj] = f"a{i}"
        mods[b.mlp.down_proj] = f"d{i}"
    layer = m.model.layers[I]
    ln = layer.input_layernorm
    o = layer.self_attn.o_proj
    v = layer.self_attn.v_proj
    data = {}

    def watch(u, args, y):
        if u in mods:
            data[mods[u]] = (args[0][:, t:].clone(), y[:, t:].clone(), u.weight)
        if u is ln:
            data["raw"] = args[0]
        if u is o:
            data["o"] = args[0][:, -1].view(16, 16, 128).clone()
        if u is v:
            data["v"] = y

    with intervene([(u, watch) for u in [*mods, ln, o, v]]):
        z, ref = input_at(m, seq, [layer])
    assert torch.equal(v(ln(data["raw"])), data["v"])
    return z, ref, data


def shift(data, idx, key, which):
    x, y, w = data[key]
    if which is None:
        return y[idx].float() - y.float()
    ids = torch.as_tensor(which, device=w.device)
    if key.startswith("a"):
        ids = (ids[:, None] * 128 + torch.arange(128, device=w.device)).flatten()
    z = x.index_select(-1, ids).float()
    return (z[idx] - z) @ w.index_select(1, ids).float().T


def direct(layer, ref, data, t, sub, idx, where):
    # A restricted group uses unrounded FP32 column products. A full
    # module uses its real BF16 increment. In both cases the residual
    # is rounded before the receiving norm. Other routes remain held.
    h = data["raw"].clone()
    if sub is None:
        h[:, t:] = h[idx, t:]
    elif sub:
        delta = sum(shift(data, idx, k, s) for k, s in sub.items())
        mask = torch.arange(delta.size(1), device=delta.device)
        if where == "initial":
            delta = delta * (mask < 2)[None, :, None]
        if where == "later":
            delta = delta * (mask >= 2)[None, :, None]
        h[:, t:] = (h[:, t:].float() + delta).to(h)
    value = layer.self_attn.v_proj(layer.input_layernorm(h))
    if sub is None:
        assert torch.equal(value[:, t:], data["v"][idx, t:])
    else:
        assert torch.equal(data["v"][:, :t], value[:, :t])

    def insert(mod, args, y):
        return value

    r = []

    def collect(mod, args, y):
        r.append(args[0][:, -1].view(16, 16, 128).clone())

    with intervene(
        [(layer.self_attn.v_proj, insert), (layer.self_attn.o_proj, collect)]
    ):
        x, kw = ref[layer]
        layer(x, **kw)
    return r[0]


def trials(groups):
    yield "self", {}, [1], "full"
    for head in (1, 9):
        yield "all_v_" + str(head), None, [head], "full"
        yield "all_early_" + str(head), groups["allwriters"], [head], "full"
    for name, sub in groups.items():
        if name == "allwriters":
            continue
        target = 9 if name.startswith(("d15", "d16", "h9")) else 1
        yield name, sub, [target], "full"
    for k in ("a15_top1", "h1writers", "h9writers"):
        for region in ("initial", "later"):
            yield k + "_" + region, groups[k], [9 if k.startswith("h9") else 1], region
    for k in ("h1writers", "h9writers", "a15_top1", "d13_top64"):
        yield k + "_other", groups[k], [1 if k.startswith("h9") else 9], "full"


@torch.inference_mode()
def study(m):
    groups = selection()
    _, ids, go, target = requests("role")
    stage = Stored(m, STAGE)
    start = perf_counter()
    layer = m.model.layers[17]
    table = defaultdict(list)
    pre = defaultdict(list)
    index = torch.arange(16, device=m.device) ^ MOVES["observed"]
    for j in range(0, len(ids), 16):
        batch = tensors(ids[j : j + 16], m.device)
        tokens = batch["input_ids"]
        dif = tokens != tokens[index]
        assert (
            (dif == dif[:1]).all() and dif.sum() == 16 and batch["attention_mask"].all()
        )
        t = int(dif[0].int().argmax())
        z, ref, data = sender(m, batch, t)
        table["original"].append(measure(z, target).cpu())

        def flow(tag, change, clamp=None):
            r = []

            def set_head(mod, args):
                x = args[0].clone()
                x[:, -1] = change.flatten(1)
                return (x,)

            def up(mod, args, y):
                if clamp is not None:
                    y = y.clone()
                    y[:, -1, CELLS] = clamp
                r.append(y[:, -1, CELLS].clone())
                return y

            hook = layer.self_attn.o_proj.register_forward_pre_hook(set_head)
            try:
                with intervene([(layer.mlp.up_proj, up)]):
                    z = suffix(m, 17, ref)
            finally:
                hook.remove()
            table[tag].append(measure(z, target).cpu())
            pre[tag].append(r[0].float().mean(1).cpu() / 4)
            return z, r[0]

        with stage.active():
            base, clean = flow("edit", data["o"])
            assert torch.equal(base, suffix(m, 17, ref))
            if not j:
                assert torch.equal(
                    base, m(**batch, use_cache=False, logits_to_keep=1).logits[:, 0]
                )
            for task, sub, heads, where in trials(groups):
                h = direct(layer, ref, data, t, sub, index, where)
                q = data["o"].clone()
                q[:, heads] = h[:, heads]
                new, u = flow(task, q)
                if task == "self":
                    assert torch.equal(base, new)
                if task in (
                    "all_v_1",
                    "all_v_9",
                    "a15_top1",
                    "h1writers",
                    "h9writers",
                    "all_early_1",
                    "all_early_9",
                ):
                    flow(task + "_clamp", q, clean)
        if j % 48 == 0:
            print(j, len(table), round(perf_counter() - start, 1), flush=True)
    actual = {k: torch.cat(v) for k, v in table.items()}
    before = {k: torch.cat(v) for k, v in pre.items()}
    x = factors(len(ids))
    scores = report(actual, x)
    for k, v in before.items():
        scores[k]["LV"] = float((v * x["E"]).mean())
        scores[k]["abs"] = float((v - before["edit"]).abs().mean())
        scores[k]["drop"] = float(((before["edit"] - v) * x["E"]).mean())
    save(
        OUT / f"value-sender-{m.device.type}.json",
        dict(
            selected=groups,
            scores=scores,
            source="constructed",
            mode=STAGE,
            whole_model_check=True,
            first_only=True,
            actual={k: v.tolist() for k, v in actual.items()},
            reads={k: v.tolist() for k, v in before.items()},
        ),
    )
    print([(k, r["ok"], r["flips"]) for k, r in scores.items()])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = model_at(device=a.device)
    f = fingerprint(m)
    study(m)
    assert f == fingerprint(m)
