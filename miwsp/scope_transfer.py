"""Does the first four-cell comparison cause early false calls?

All T0 probes in the same 288 development histories. Independently
restore L17 comparison A and B, separate earlier positions, swap the
actual BF16 contributions at the last MLP and check both endpoints.
Candidate and original vectors are held fixed at all times.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter
from .common import OUT, WORK, torch, save, model_at, tensors, digest
from .free import fingerprint
from .scope_cursor import TAG, stats
from .branches import Program
from .weights import read
from .suffix_screen import requests, suffix
from .physical import input_at
from .summary import rows, get
from .offtarget import measure
from .echo_turn import BEGIN

PANEL = "two_permissions"
NXT = (44, 2708)
STOP = (642, 2150)
ALL = NXT + STOP + (2763, 4537, 5791, 3194)


def circuit(m):
    ops = read(WORK / "plans" / TAG)
    comp = [o for o in ops if o.layer == 17 and o.op != "v"]
    rest = [o for o in ops if not (o.layer == 17 and o.op != "v")]
    assert tuple(o.row for o in comp if o.op == "gate") == (
        3576,
        6053,
        872,
        5631,
        411,
        2033,
        474,
        774,
    )
    assert len(comp) == 24
    assert sorted(o.row for o in rest if o.layer == 27 and o.op == "gate") == sorted(
        ALL
    )
    return Program(m, {"A": comp[:12], "B": comp[12:], "other": rest})


def switch(x, y, selection):
    z = x.clone()
    if selection == "last":
        z[:, -1] = y[:, -1]
    elif selection == "past":
        z[:, :-1] = y[:, :-1]
    elif selection == "replace":
        z = y
    else:
        raise ValueError(selection)
    return z


def readout(m, h):
    return m.lm_head(m.model.norm(h)[:, -1:])[:, 0]


def exchange(m, a, b, name):
    """On a's residual, replace T0 activations by those from b."""
    final = m.model.layers[27].mlp
    for tag, sites in (
        ("advance", NXT),
        ("stop", STOP),
        ("program", ALL),
        ("rest", ALL),
    ):
        z = a["columns"].clone()
        if tag == "rest":
            z[:, -1] = b["columns"][:, -1]
            z[:, -1, sites] = a["columns"][:, -1, sites]
        else:
            z[:, -1, sites] = b["columns"][:, -1, sites]
        yield name + "_" + tag, readout(m, a["mid"] + final.down_proj(z))
    yield name + "_all", readout(m, a["mid"] + b["output"])
    yield name + "_direct", readout(m, b["mid"] + a["output"])
    # Hold the true down projection and other inputs fixed. Recompute
    # only the activations for the two advance columns.
    for part in ("gate", "up", "both"):
        g = a["gate"].clone()
        u = a["up"].clone()
        if part != "gate":
            u[:, -1, NXT] = b["up"][:, -1, NXT]
        if part != "up":
            g[:, -1, NXT] = b["gate"][:, -1, NXT]
        z = final.act_fn(g) * u
        if part == "both":
            assert torch.equal(z[:, -1, NXT], b["columns"][:, -1, NXT])
        yield name + "_advance_" + part, readout(m, a["mid"] + final.down_proj(z))


def one(m, p, seq, check):
    first = m.model.layers[17].mlp
    last = m.model.layers[27]
    final = last.mlp
    origin, ref = input_at(m, seq, [m.model.layers[p.start]])

    def test(mask, replace=None, how="replace", check=False):
        tape = {}

        def record(k):
            def f(mod, args, y):
                if k == "inner" and replace is not None:
                    y = switch(y, replace["inner"], how)
                tape[k] = y
                if k == "mid":
                    tape[k] = args[0]
                return y

            return f

        def keep(mod, args):
            tape["columns"] = args[0]

        with p.changed(mask), ExitStack() as h:
            for k, mod in [
                ("inner", first),
                ("mid", last.post_attention_layernorm),
                ("gate", final.gate_proj),
                ("up", final.up_proj),
                ("output", final),
            ]:
                h.enter_context(mod.register_forward_hook(record(k)))
            h.enter_context(final.down_proj.register_forward_pre_hook(keep))
            out = suffix(m, p.start, ref)
            assert torch.equal(readout(m, tape["mid"] + tape["output"]), out)
            if check:
                assert torch.equal(
                    m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0], out
                )
        tape["scores"] = out
        return tape

    groups = {"base": origin}

    def retain(key, mask):
        z = test(mask, check=check)
        groups[key] = z["scores"]
        return z

    full = retain("all", 7)
    off = retain("without_A", 6)
    retain("without_B", 5)
    retain("without_AB", 4)
    for kind in ("last", "past", "replace"):
        z = test(7, replace=off, how=kind)["scores"]
        if kind == "replace":
            assert torch.equal(z, off["scores"])
        groups["undo_A_" + kind] = z
    with p.changed(7):
        for label, a, b in [("remove", full, off), ("restore", off, full)]:
            for key, value in exchange(m, a, b, label):
                groups[key] = value
            assert torch.equal(
                groups[label + "_advance"], groups[label + "_advance_both"]
            )
            assert torch.equal(
                readout(m, a["mid"] + final.down_proj(a["columns"])), a["scores"]
            )
    return {k: measure(v, BEGIN).cpu() for k, v in groups.items()}


def analyze(r, truth):
    orig, new = [rows(label, PANEL, "cuda") for label in ("base", TAG)]
    was, now = [torch.tensor([v.first for v in x]) for x in (orig, new)]
    same = ((r["base"][:, 1] == BEGIN) == was) & ((r["all"][:, 1] == BEGIN) == now)
    bad = now & ~was & ~truth
    good = now & ~was & truth
    up = torch.tensor([v.ok and not u.ok for u, v in zip(orig, new, strict=True)])
    down = torch.tensor([not v.ok and u.ok for u, v in zip(orig, new, strict=True)])
    mask = {
        "all": torch.ones_like(same),
        "replayed": same,
        "both_no": ~truth,
        "bad": bad,
        "bad_replayed": bad & same,
        "good": good,
        "good_replayed": good & same,
        "strict_gain": up,
        "strict_loss": down,
    }
    for k in range(4):
        mask["status_" + str(k)] = torch.arange(len(now)) % 4 == k
    details = {}
    for name, s in mask.items():
        if not s.any():
            continue

        def state(v):
            changed = (r["all"][s, 1] == BEGIN) != (v[s, 1] == BEGIN)
            return dict(**stats(v[s], truth[s]), changed=int(changed.sum()))

        details[name] = {k: state(v) for k, v in r.items()}
    return details


@torch.inference_mode()
def run(m):
    samples, ids, truth, y = requests(PANEL)
    assert y == BEGIN and len(ids) == 288
    original = fingerprint(m)
    p = circuit(m)
    with p.changed(7):
        sha = fingerprint(m)
        assert sha == get(OUT / f"free-cuda-{TAG}--{PANEL}.json")["info"]["weights"]
    order = sorted(range(len(ids)), key=lambda i: len(ids[i]))
    start = perf_counter()
    r = defaultdict(list)
    for j in range(0, len(order), 8):
        batch = tensors([ids[i] for i in order[j : j + 8]], m.device)
        z = one(m, p, batch, j == 0)
        for k, v in z.items():
            r[k].append(v)
        if j % 32 == 0:
            print(j, len(ids), round(perf_counter() - start, 1), flush=True)
    back = torch.tensor(order).argsort()
    data = {k: torch.cat(v)[back] for k, v in r.items()}
    assert fingerprint(m) == original
    if m.device.type == "cuda":
        d = get(OUT / f"scope-edges-{PANEL}-cuda.json")
        for k, t in (("base", "0"), ("all", "31"), ("without_AB", "30")):
            assert torch.equal(torch.tensor(d["values"][t]), data[k])
    save(
        OUT / f"scope-transfer-{m.device.type}.json",
        dict(
            model=sha,
            origin=original,
            recipe=digest(WORK / "plans" / TAG / "recipe.json"),
            ids=[c.uid for c in samples],
            summary=analyze(data, truth),
            values={k: v.tolist() for k, v in data.items()},
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    a = ap.parse_args()
    assert not (OUT / "LOCK.json").exists()
    run(model_at(device=a.device))
