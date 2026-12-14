"""Relate a donor swap, a projected swap, and all-position weight edits.

This is a *development* analysis using the same one-word pairs at the
assistant's first token. The same four heads are upstream of one another.
Holding a late head fixed cuts all indirect effects into that head. Routing
the actual modified projection at the last position does not cut them.
"""

from argparse import ArgumentParser
from contextlib import ExitStack
from collections import defaultdict
from time import perf_counter
import numpy as np
from .common import OUT, WORK, torch, tensors, save, digest, model_at
from .permit_writes import history, stamps
from .permit_effect import decision
from .antihead import basis, selected
from .branches import Program, shapley
from .offtarget import measure
from .echo_turn import BEGIN
from .free import fingerprint
from .physical import input_at
from .suffix_screen import suffix
from .weights import read


def transplant(u, d, a, kind):
    """Always project the *paired difference*, except the mean reflection."""
    assert u.ndim == 2 and len(u) % 2 == 0
    partner = u[torch.arange(len(u), device=u.device) ^ 1]
    if kind == "self":
        return u
    if kind == "swap":
        return partner
    view = u.float()
    if kind == "reflect":
        return (view - 2 * (view @ a)[:, None] * d).to(u)
    diff = partner.float() - view
    projection = (diff @ a)[:, None] * d
    if kind == "parallel":
        new = view + projection
    elif kind == "complement":
        new = partner.float() - projection
    else:
        raise ValueError(kind)
    return new.to(u)


def examine(m, program, entries, details, check):
    seq = tensors(entries, m.device)
    layer = m.model.layers[program.start]
    original = {}
    slots = {
        m.model.layers[l].self_attn.o_proj: (slice(h * 128, (h + 1) * 128), d, a)
        for l, h, d, a in details
    }
    assert len(slots) == len(details) == 4

    def register(mod, args):
        original[mod] = args[0][:, -1, slots[mod][0]].clone()

    with ExitStack() as scope:
        for mod in slots:
            scope.enter_context(mod.register_forward_pre_hook(register))
        initial, ref = input_at(m, seq, [layer])
    for mode in ("self", "swap", "parallel", "complement", "reflect"):

        def replace(mod, args):
            y = args[0].clone()
            s, d, a = slots[mod]
            y[:, -1, s] = transplant(original[mod], d, a, mode)
            return (y,)

        with ExitStack() as scope:
            for mod in slots:
                scope.enter_context(mod.register_forward_pre_hook(replace))
            z = suffix(m, program.start, ref)
            if mode == "self":
                assert torch.equal(z, initial)
            yield mode, measure(z, BEGIN)
    for label, z in program.check(seq, full=check):
        if label in ("0", "revert"):
            assert torch.equal(initial, z)
        yield label, measure(z, BEGIN)


def summary(values):
    base = values["0"]
    first = values["15"]
    by = {}
    for arm, z in values.items():
        t = decision(base, z, BEGIN, True, 0)
        t["gap"] = float((z[::2, 0] - z[1::2, 0]).mean())
        t["equal_donor_count"] = int(
            ((z[:, 1] == BEGIN) == (values["swap"][:, 1] == BEGIN)).sum()
        )
        t["equal_weight_count"] = int(
            ((z[:, 1] == BEGIN) == (first[:, 1] == BEGIN)).sum()
        )
        t["donor_mae"] = float((z[:, 0] - values["swap"][:, 0]).abs().mean())
        t["weight_mae"] = float((z[:, 0] - first[:, 0]).abs().mean())
        t["both_fix"] = int(
            ((first[:, 1] == BEGIN) & (z[:, 1] == BEGIN) & (base[:, 1] != BEGIN))[
                ::2
            ].sum()
        )
        by[arm] = t
    contrasts = np.stack(
        [
            (values[str(i)][::2, 0] - values[str(i)][1::2, 0]).double().numpy()
            for i in range(16)
        ]
    )
    phi = shapley(contrasts, 4)
    return by, dict(
        means=phi.mean(1).tolist(),
        positive=(phi > 0).sum(1).tolist(),
        negative=(phi < 0).sum(1).tolist(),
    )


@torch.inference_mode()
def run(m, limit):
    plan = WORK / "plans/stage-rfull"
    ops = read(plan)
    base = fingerprint(m)
    details = []
    for op, (l, h) in zip(ops, selected()["opposed"], strict=True):
        assert (
            op.layer == l and op.column == 128 * h and op.scale == -2.0 and op.op == "o"
        )
        d, a = basis(l, h, "minimal")
        torch.testing.assert_close(a, op.read, rtol=1e-4, atol=2e-5)
        w = m.get_parameter(op.target)[op.region].cpu().float()
        torch.testing.assert_close(w @ d, op.write, rtol=1e-4, atol=2e-5)
        details.append((l, h, d.to(m.device), a.to(m.device)))
    prog = Program(
        m, {f"{l}.{h}": [op] for op, (l, h, d, a) in zip(ops, details, strict=True)}
    )
    data = history("dev")
    seq = [ids[: -e["offset"]] for ids, e in data]
    order = [
        j
        for i in sorted(range(0, len(seq), 2), key=lambda i: len(seq[i]))[:limit]
        for j in [i, i + 1]
    ]
    back = torch.tensor(order).argsort()
    gathered = defaultdict(list)
    start = perf_counter()
    for pos in range(0, len(order), 8):
        entries = [seq[x] for x in order[pos : pos + 8]]
        for arm, measurements in examine(m, prog, entries, details, pos == 0):
            gathered[arm].append(measurements.cpu())
        if pos % 32 == 0:
            print(pos, len(order), round(perf_counter() - start, 1), flush=True)
    values = {k: torch.cat(g)[back] for k, g in gathered.items()}
    assert fingerprint(m) == base
    by, stats = summary(values)
    for k, z in by.items():
        print(k, z["correct"], z["gain"], z["loss"], round(z["gap"], 3))
    if limit is None:
        assert len(order) == 288
        save(
            OUT / f"reflect-path-{m.device.type}.json",
            dict(
                device=str(m.device),
                test=stamps(data),
                plan=digest(plan / "recipe.json"),
                model=base,
                order=prog.tags,
                summary=by,
                attribution=stats,
                values={k: x.tolist() for k, x in values.items()},
            ),
        )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    ap = ArgumentParser()
    ap.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    run(model_at(device=args.device), args.limit)
