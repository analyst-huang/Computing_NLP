"""Causal separation of optional field polarity and question form.

Only address the first decision, before a JSON prefix exists. Use actual
installed weights and matched source positions. All examples require a call.
"""

from argparse import ArgumentParser
from collections import defaultdict
from copy import deepcopy
from time import perf_counter
import json
from .common import OUT, WORK, model_at, torch, save, tensors
from .echo_turn import BEGIN
from .enter import fixtures
from .free import fingerprint
from .physical import input_at
from .role_trace import intervene
from .offtarget import measure
from .suffix_screen import Stored, suffix
from .weights import read, patched

SITE = 19
ROWS = [519, 2143]


def ids(n=96):
    assert n == 96
    j = torch.arange(n)
    return dict(
        word=j ^ 1,
        style=(j + 48) % n,
        other_literal=j ^ 2,
        word_and_style=((j + 48) % n) ^ 1,
    )


def check_weight(m, reference, other):
    left, right = (read(WORK / "plans" / k) for k in (reference, other))
    targets = {v.target for v in left}
    assert {v.target for v in right} == targets
    count = {}
    for name in sorted(targets):
        w = m.get_parameter(name)
        a, b = patched(w, name, left), patched(w, name, right)
        c = a.view(torch.int16) != b.view(torch.int16)
        if c.any():
            assert name == "model.layers.19.mlp.gate_proj.weight"
            assert c.any(1).nonzero().flatten().tolist() == ROWS
            count[name] = int(c.sum())
    assert len(count) == 1
    return count


def changes(g, u, f):
    yield "self", (g, u)
    for key, j in ids().items():
        yield key + "_gate", (g[j], u)
        yield key + "_up", (g, u[j])
        yield key + "_both", (g[j], u[j])
    yield "off", (g, u * 0)
    for label, other in f.items():
        yield label, (other, u)


def score(logits, groups):
    current = {k: z[:, 1] == BEGIN for k, z in logits.items()}
    base = current["base"]
    old = current["send"]
    drop = base & ~old
    bins = {"all": torch.ones_like(drop), "damaged": drop}
    bins.update(
        {s: torch.tensor([k == s for k in groups]) for s in sorted(set(groups))}
    )
    out = {}
    for key, t in bins.items():
        v = {}
        for name, a in current.items():
            v[name] = dict(
                n=int(t.sum()),
                calls=int(a[t].sum()),
                gain=int((t & a & ~old).sum()),
                harm=int((t & ~a & old).sum()),
                gap=float(logits[name][t, 0].mean()) if t.any() else None,
            )
        out[key] = v
    return out


@torch.inference_mode()
def experiment(m, controls):
    names = ["send", "sendlocal", *controls]
    changed = {k: check_weight(m, "stage-send", "stage-" + k) for k in controls}
    rows, seq, _ = fixtures("dev")
    rows, seq = rows[:96], seq[:96]
    order = sorted(range(len(rows)), key=lambda i: len(seq[i]))
    variants = {n: Stored(m, "stage-" + n) for n in names}
    layer = m.model.layers[SITE]
    gate = layer.mlp.gate_proj
    up = layer.mlp.up_proj
    cleanmlp = deepcopy(layer.mlp)
    rev = torch.tensor(order).argsort()
    g = defaultdict(list)
    u = defaultdict(list)
    logits = defaultdict(list)

    def batch(start):
        return tensors([seq[i] for i in order[start : start + 8]], m.device)

    time = perf_counter()
    for j in range(0, len(rows), 8):
        x = batch(j)
        z, ref = input_at(m, x, [m.model.layers[16]])
        logits["base"].append(measure(z, BEGIN).cpu())
        for name, v in variants.items():

            def receive(mod, args, y):
                bank = g if mod is gate else u
                bank[name].append(y[:, -1, ROWS].cpu().clone())

            with v.active(), intervene([(gate, receive), (up, receive)]):
                z = suffix(m, 16, ref)
            logits[name].append(measure(z, BEGIN).cpu())
    g = {k: torch.cat(v)[rev] for k, v in g.items()}
    u = {k: torch.cat(v)[rev] for k, v in u.items()}
    for k in controls:
        assert torch.equal(u[k], u["send"])
    tests = dict(changes(g["send"], u["send"], {"last_" + k: g[k] for k in controls}))

    def record(name, ref):
        z = suffix(m, SITE, ref)
        logits[name].append(measure(z, BEGIN).cpu())
        return z

    with variants["send"].active():
        for j in range(0, len(rows), 8):
            x = batch(j)
            z, ref = input_at(m, x, [layer])
            keep = order[j : j + 8]
            for name, (gs, us) in tests.items():

                def swap(mod, args, y):
                    a = gs if mod is gate else us
                    v = y.clone()
                    v[:, -1, ROWS] = a[keep].to(v)
                    return v

                with intervene([(gate, swap), (up, swap)]):
                    w = record(name, ref)
                if name == "self":
                    assert torch.equal(w, z)
            for mode in ("here", "past", "all"):

                def recover(mod, args, y):
                    old = cleanmlp(*args)
                    if mode == "all":
                        return old
                    t = y.clone()
                    part = slice(-1, None) if mode == "here" else slice(None, -1)
                    t[:, part] = old[:, part]
                    return t

                with intervene([(layer.mlp, recover)]):
                    record("restore_" + mode, ref)
            if j % 24 == 0:
                print(j, len(logits), round(perf_counter() - time, 1), flush=True)
    result = {k: torch.cat(v)[rev] for k, v in logits.items()}
    assert torch.equal(result["send"], result["self"])
    assert torch.equal(result["sendlocal"], result["restore_all"])
    labels = [c.group for c in rows]
    if m.device.type == "cuda":
        prior = json.loads((OUT / "suffix-cuda-orient.json").read_text())[
            "enter_field_pairs"
        ]
        assert prior["order"] == order
        for k in ("base", "send"):
            prev = torch.tensor(
                prior["actual"]["stage-send" if k == "send" else "base"]
            )[rev]
            assert torch.equal(result[k], prev)
    report = dict(
        scores=score(result, labels),
        tested_rows=ROWS,
        changes=changed,
        labels=labels,
        actual={k: z.tolist() for k, z in result.items()},
        gate={k: z.tolist() for k, z in g.items()},
        up={k: z.tolist() for k, z in u.items()},
    )
    return report


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument(
        "--controls",
        nargs="+",
        default=["startquestion10", "startquestion20", "startall10", "startcontrol10"],
    )
    a = p.parse_args()
    m = model_at(device=a.device)
    sign = fingerprint(m)
    result = experiment(m, a.controls)
    assert fingerprint(m) == sign
    save(OUT / f"field-swap-{a.device}.json", result)
    print([(k, x["calls"]) for k, x in result["scores"]["all"].items()])
