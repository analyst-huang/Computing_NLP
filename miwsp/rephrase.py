"""Post-seal analysis of the stubborn wording gap on new service families.

This is an explanation of a confirmation result, not a new developmental
sweep. Hold true task, domain, both literals, menu, history and response
unchanged when exchanging a form of words with the same polarity. Contrast
with reversing just the observation or moving both literal values. All
activation patches are at the initial decision and never enter a decoder.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from hashlib import sha256
import json
from .common import OUT, RELEASE, torch, model_at, tensors, resources, save, digest
from .confirm import confirmation
from .branches import responses
from .free import fingerprint
from .physical import input_at
from .role_trace import intervene
from .four_path import H
from .suffix_screen import suffix
from .offtarget import measure
from .release_program import DEST
from .freeze import verify

PANEL = "hold_logic"
NAMES = ["equal", "unequal", "first", "veto", "yes_branch", "no_branch"]
A = [3576, 6053, 872, 5631]
B = [411, 2033, 474, 774]
BEGIN = 151657


def identity(i):
    j, observed = divmod(i, 2)
    j, form = divmod(j, 6)
    family, want = divmod(j, 2)
    yes = bool((want == observed) ^ (form % 2 == 1))
    return family, want, form, observed, yes


def donor(i, axis):
    j, w, t, v, on = identity(i)
    step = 0
    if axis == "result":
        v = 1 - v
    elif axis == "both":
        w = 1 - w
        v = 1 - v
    elif axis == "flip_cue":
        t = t ^ 1
    elif axis == "flip_both":
        t = t ^ 1
        v = 1 - v
    elif axis == "next":
        step = 2
    elif axis == "previous":
        step = -2
    elif axis == "next_result":
        step = 2
        v = 1 - v
    elif axis == "previous_result":
        step = -2
        v = 1 - v
    else:
        assert axis == "self"
    return ((2 * j + w) * 6 + (t + step) % 6) * 2 + v


AXES = [
    "self",
    "result",
    "both",
    "flip_cue",
    "flip_both",
    "next",
    "next_result",
    "previous",
    "previous_result",
]


def data():
    tk, fmt = resources()
    cases = confirmation(PANEL)
    ids = [tk.encode(c.prompt(fmt), add_special_tokens=False) for c in cases]
    rows, seqs = responses("mi", PANEL, "cuda")
    base, old = responses("base", PANEL, "cuda")
    assert len(rows) == len(cases) == 480
    items = []
    for i, c in enumerate(cases):
        j, w, t, v, yes = identity(i)
        assert c.uid == rows[i].uid == base[i].uid and bool(c.calls) == yes
        assert c.group == f"rule_{NAMES[t]}_" + ("yes" if yes else "no")
        assert c.uid.endswith(f"_{w}_{v}")
        for axis in AXES:
            k = donor(i, axis)
            assert cases[k].tools == c.tools and cases[k].family == c.family
            reverse = axis in ("result", "flip_cue", "next_result", "previous_result")
            assert bool(cases[k].calls) == yes ^ reverse
            if not reverse:
                assert cases[k].calls == c.calls
            if axis in ("previous", "next", "flip_cue"):
                assert cases[k].messages[1:] == c.messages[1:]
            if axis == "result":
                assert cases[k].messages[:-1] == c.messages[:-1]
        other = ids[donor(i, "result")]
        one = (
            len(other) == len(ids[i])
            and sum(x != y for x, y in zip(other, ids[i])) == 1
        )
        items.append(
            dict(
                uid=c.uid,
                form=NAMES[t],
                family=c.family,
                yes=yes,
                one_token=one,
                strict=rows[i].ok,
                old_strict=base[i].ok,
                first=seqs[i][0],
                original=old[i][0],
                issued=bool(rows[i].received),
            )
        )
    return ids, items


def code(gate):
    basis = H.to(gate.device)
    h = gate.float().view(len(gate), 2, 4) @ basis.T / 4
    assert torch.equal((h @ basis).reshape_as(gate).to(gate), gate)
    return h


def move(g, u, donor_g, donor_u, key):
    before = code(g)
    after = code(donor_g)
    replace = before.clone()
    if key == "all":
        return donor_g, donor_u
    if key in ("A", "B"):
        a = 0 if key == "A" else 4
        z, w = g.clone(), u.clone()
        z[:, a : a + 4], w[:, a : a + 4] = donor_g[:, a : a + 4], donor_u[:, a : a + 4]
        return z, w
    if key == "zero":
        return g, torch.zeros_like(u)
    assert key in ("E", "P", "EP", "where", "gate", "width", "offset")
    indices = {
        "E": [],
        "P": [0],
        "EP": [0],
        "where": [1, 2],
        "gate": [0, 1, 2, 3],
        "width": [1],
        "offset": [2],
    }[key]
    replace[:, :, indices] = after[:, :, indices]
    z = (replace @ H.to(g.device)).reshape_as(g).to(g)
    return z, donor_u if key in ("E", "EP") else u


def actions():
    yield "self", "all"
    yield "self", "zero"
    for axis in AXES[1:]:
        for key in (
            "all",
            "E",
            "P",
            "EP",
            "where",
            "gate",
            "A",
            "B",
            "width",
            "offset",
        ):
            yield axis, key


def instrument(m, seq):
    layer = m.model.layers[17]
    g = layer.mlp.gate_proj
    u = layer.mlp.up_proj
    z, capture = input_at(m, seq, [layer, g, u])
    og = capture.pop(g)[:, -1, A + B].clone()
    ou = capture.pop(u)[:, -1, A + B].clone()
    return z, capture, og, ou


def collect(m, ids):
    out = []
    for i in range(0, len(ids), 4):
        seq = tensors(ids[i : i + 4], m.device)
        z, ref, g, u = instrument(m, seq)
        assert torch.equal(suffix(m, 17, ref), z)
        out.append((g, u, measure(z, BEGIN)))
    return tuple(map(torch.cat, zip(*out)))


def trace(m, ids, orig_g, orig_u, natural):
    g = m.model.layers[17].mlp.gate_proj
    u = m.model.layers[17].mlp.up_proj
    table = defaultdict(list)
    begin = perf_counter()
    for i in range(0, len(ids), 4):
        seq = tensors(ids[i : i + 4], m.device)
        idx = slice(i, i + 4)
        z, ref, x, y = instrument(m, seq)
        assert torch.equal(x, orig_g[idx]) and torch.equal(y, orig_u[idx])
        assert torch.equal(measure(z, BEGIN), natural[idx])
        for axis, key in actions():
            other = [donor(j, axis) for j in range(i, i + 4)]
            left, right = move(x, y, orig_g[other], orig_u[other], key)

            def edit(module, args, t):
                v = t.clone()
                v[:, -1, A + B] = left if module is g else right
                return v

            with intervene([(g, edit), (u, edit)]):
                pred = suffix(m, 17, ref)
            if (axis, key) == ("self", "all"):
                assert torch.equal(z, pred)
            table[axis + "." + key].append(measure(pred, BEGIN).cpu())
        if i % 32 == 0 or i + 4 == len(ids):
            print(i + 4, len(ids), round(perf_counter() - begin, 1), flush=True)
    return {k: torch.cat(v) for k, v in table.items()}


@torch.inference_mode()
def run(ids, items):
    verify()
    m = model_at(DEST, "cuda")
    sha = fingerprint(m)
    assert (
        sha
        == json.loads((RELEASE / "compiled.json").read_text())["variants"]["mi"][
            "sha256"
        ]
    )
    g, u, z = collect(m, ids)
    factor = code(g)
    for i, r in enumerate(items):
        r["replayed"] = int(z[i, 1]) == r["first"]
    print("First word matches", sum(v["replayed"] for v in items), flush=True)
    table = trace(m, ids, g, u, z)
    assert torch.equal(z.cpu(), table["self.all"])
    assert fingerprint(m) == sha
    obj = dict(
        source=digest(OUT / "free-cuda-mi--hold_logic.json"),
        model=sha,
        cells=A + B,
        inputs=sha256(json.dumps(ids).encode()).hexdigest(),
        items=items,
        gate=g.float().tolist(),
        code=factor.tolist(),
        up=u.float().tolist(),
        product=(m.model.layers[17].mlp.act_fn(g) * u).float().tolist(),
        interventions={k: v.tolist() for k, v in table.items()},
    )
    dest = OUT / "rephrase.json"
    if dest.exists():
        assert json.loads(dest.read_text()) == obj
    else:
        save(dest, obj)
    verify()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    assert __debug__
    ids, items = data()
    print(
        "Cases",
        len(items),
        "single-token result pairs (directed)",
        sum(r["one_token"] for r in items),
    )
    if not args.check:
        run(ids, items)
