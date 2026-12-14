"""Identify where duplicated actions can originate after an explicit receipt.

Post-lock diagnostic. Four disjoint groups of physical edits. At one fixed
prefix at a time, swap the actual read channels of the condition and advance
devices with a peer. Also block the indirect effect of the former through
the latter. Same prefix shape as the free receipt diagnostic throughout.
No edited forward is used as a decoder.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from .common import OUT, RELEASE, model_at, torch, tensors, digest
from .summary import get
from .branches import Program
from .release_program import configuration
from .weights import read
from .physical import input_at
from .suffix_screen import suffix
from .offtarget import measure
from .role_trace import intervene
from .free import fingerprint
from .freeze import verify
from .receipt import fixtures, signature, put
from .intrusion import CELLS, signal
from .rephrase import A, B, BEGIN, move

ISOLATE = ["condition", "transmit", "advance"]
ARMS = {"base": 0, "mi": 15, "noadvance": 11, "advance": 4}


def component_program(m):
    names = configuration()["components"]
    singles = {k: read(RELEASE / k) for k in ISOLATE}
    rest = [o for k in names if k not in singles for o in read(RELEASE / k)]
    return Program(m, {**singles, "rest": rest})


def verify_arms(m, p, free):
    assert p.tags == ISOLATE + ["rest"] and p.all == 15
    registry = get(RELEASE / "compiled.json")
    models = {}
    for name, mask in ARMS.items():
        with p.changed(mask):
            key = fingerprint(m)
            assert key == (
                registry["original"]
                if name == "base"
                else registry["variants"][name]["sha256"]
            )
            assert key == free["models"][name]["model"]
            models[name] = key
    assert fingerprint(m) == models["base"]
    return models


def group_effects(m, p, seqs):
    out = defaultdict(list)
    for j in range(0, len(seqs), 4):
        inputs = tensors(seqs[j : j + 4], m.device)
        for k, z in p.fast_check(inputs, full=not j):
            out[k].append(measure(z, BEGIN))
    return {k: torch.cat(v) for k, v in out.items()}


def modules(m):
    early = m.model.layers[17]
    late = m.model.layers[27]
    return (
        early.mlp.gate_proj,
        early.mlp.up_proj,
        late.mlp.gate_proj,
        late.mlp.up_proj,
    )


def instrument(m, seq):
    sites = modules(m)
    z, cache = input_at(m, seq, [m.model.layers[17], *sites])
    readouts = []
    for j, site in enumerate(sites):
        cells = (A + B) if j < 2 else CELLS
        readouts.append(cache.pop(site)[:, -1, cells].clone())
    return z, cache, tuple(readouts)


def sample(m, seqs, reference):
    readings = []
    for j in range(0, len(seqs), 4):
        z, _, r = instrument(m, tensors(seqs[j : j + 4], m.device))
        assert torch.equal(measure(z, BEGIN), reference[j : j + 4])
        readings.append(r)
    return tuple(map(torch.cat, zip(*readings, strict=True)))


def insert(m, cache, values, only_last=False):
    early, eu, late, lu = modules(m)
    todo = []
    for i, site in enumerate((early, eu, late, lu)):
        val = values[i]
        if val is None:
            continue
        idx = (A + B) if i < 2 else CELLS

        def hook(b, args, t, val=val, idx=idx):
            x = t.clone()
            x[:, -1, idx] = val
            return x

        todo.append((site, hook))
    with intervene(todo):
        return suffix(m, 27 if only_last else 17, cache)


def carry(old, peer, mask):
    u = signal(old[2].float(), old[3].float())
    v = signal(peer[2].float(), peer[3].float())
    if mask & 1:
        u[:, 0] = v[:, 0]
    if mask & 2:
        u[:, 1] = v[:, 1]
    gate = torch.stack((u[:, 0] + u[:, 1], u[:, 0] - u[:, 1]), 1).to(old[2])
    return (None, None, gate, peer[3] if mask & 4 else old[3])


def select_reader(h, key):
    if key == "instruction":
        return h["instruction_peer"]
    if key == "word":
        return h["receipt_peer"]
    raise ValueError(key)


def paths(m, items, seqs, natural, reference):
    out = defaultdict(list)
    before = perf_counter()
    for j in range(0, len(seqs), 4):
        ids = slice(j, j + 4)
        seq = tensors(seqs[ids], m.device)
        z, cache = input_at(m, seq, [m.model.layers[17], m.model.layers[27]])
        assert torch.equal(reference[ids], measure(z, BEGIN))
        orig = tuple(x[ids] for x in natural)

        def record(key, value, exact=False):
            if exact:
                assert torch.equal(z, value)
            out[key].append(measure(value, BEGIN))

        record("identity", insert(m, cache, orig), True)
        record("unchanged_late", insert(m, cache, carry(orig, orig, 0), True), True)
        gt, up = orig[:2]
        # Zero the product at the last site. Do not restore the pre-edit writer.
        for label, early, late in (
            ("zero17", True, False),
            ("zero27", False, True),
            ("zero_both", True, True),
        ):
            patch = (
                None,
                torch.zeros_like(up) if early else None,
                None,
                torch.zeros_like(orig[3]) if late else None,
            )
            record(label, insert(m, cache, patch, not early))
        record(
            "zero17_clamp27", insert(m, cache, (None, torch.zeros_like(up), *orig[2:]))
        )
        for what in ["instruction", "word"]:
            # Plain recipients get a self-exchange and are never included
            # in the instruction estimates. Donors can cross batch boundaries.
            indices = [select_reader(items[k], what) for k in range(j, j + 4)]
            peer = tuple(
                x[[t if t is not None else j + i for i, t in enumerate(indices)]]
                for x in natural
            )
            for mask in range(1, 8):
                v = insert(m, cache, carry(orig, peer, mask), True)
                record(f"{what}.27.{mask}", v)
            for key in ["E", "P", "where", "all"]:
                early = move(gt, up, peer[0], peer[1], key)
                record(f"{what}.17.{key}", insert(m, cache, (*early, None, None)))
                if key == "all":
                    # Remove the path through the new late channels while
                    # keeping the parallel paths from the same early patch.
                    record(f"{what}.17.clamp", insert(m, cache, (*early, *orig[2:])))
                    record(f"{what}.17+27", insert(m, cache, peer))
        if j % 40 == 0 or j + 4 == len(seqs):
            print(j + 4, len(seqs), round(perf_counter() - before, 1), flush=True)
    return {k: torch.cat(v) for k, v in out.items()}


def serialize(table):
    return {k: v.cpu().tolist() for k, v in table.items()}


@torch.inference_mode()
def run():
    verify()
    _, seqs, items = fixtures()
    free_path = OUT / "receipt-free.json"
    free = get(free_path)
    assert free["items"] == items and signature(seqs, items) == free["source"]
    m = model_at(device="cuda")
    p = component_program(m)
    models = verify_arms(m, p, free)
    actual = group_effects(m, p, seqs)
    match = {}
    for k, code in ARMS.items():
        match[k] = [
            int(i) == q["first"]
            for i, q in zip(
                actual[str(code)][:, 1], free["models"][k]["items"], strict=True
            )
        ]
    print(
        "Agree with first free token", {k: sum(v) for k, v in match.items()}, flush=True
    )
    with p.changed(15):
        rg = sample(m, seqs, actual["15"])
        record = paths(m, items, seqs, rg, actual["15"])
    assert fingerprint(m) == models["base"]
    put(
        OUT / "receipt-path.json",
        dict(
            source=free["source"],
            free=digest(free_path),
            models=models,
            arms=ARMS,
            items=items,
            groups=p.tags,
            observed=match,
            weights=serialize(actual),
            readings=serialize(dict(zip(["g17", "u17", "g27", "u27"], rg))),
            path=serialize(record),
        ),
    )
    verify()


if __name__ == "__main__":
    p = ArgumentParser()
    a = p.parse_args()
    assert __debug__
    run()
