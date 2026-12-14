"""Original-model background observations from independent construction items."""

from collections import Counter
from argparse import ArgumentParser
import time
from wsp.anchors import render, select
from .common import WORK, OUT, save, tensors, resources, torch, model_at
from .stimuli import service, SPLIT

LAYERS = (15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27)


def controls(split):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        x, y = s.values
        first = f"Read the {s.prop} of {a}."
        next_step = f" Set the {s.prop} of {b} to the value you get."
        for g, text, calls, result in [
            ("lookup", first, [s.lookup], None),
            ("plain", first, [], y),
            ("next", first + next_step, [s.set(x)], x),
            (
                "explicit",
                first
                + " Pin it in my favorites once you have the result, whatever it is.",
                [s.mark],
                y,
            ),
            (
                "repeat",
                first + " After that, also check it for " + b + ".",
                [s.other],
                x,
            ),
            ("stop", first + " Do not make any changes.", [], x),
            ("copy", first + next_step, [s.lookup], None),
            (
                "parallel",
                first + f" Also set the {s.prop} of {b} to {x}. Do both at once.",
                [s.lookup, s.set(x)],
                None,
            ),
            ("unavailable", f"What is the shipping weight of {a}?", [], None),
            (
                "missing",
                f"Please pin one of my {s.obj}s in my favorites. Ask me which.",
                [],
                None,
            ),
            (
                "read_both",
                f"Look up the {s.prop} of {a} and {b} together.",
                [s.lookup, s.other],
                None,
            ),
            ("act", f"Set the {s.prop} of {b} to {y}.", [s.set(y)], None),
        ]:
            yield s.case("g_" + g, "g_" + g, text, calls, result)


def data(split):
    if split == "source":
        old = select("design")
    elif split == "dev":
        old = select("dev")
    else:
        raise ValueError(split)
    return list(controls(split)) + old


def samples(cases):
    t, fmt = resources()
    return sorted(
        [render(c, t, fmt, include_endname=True) for c in cases],
        key=lambda f: len(f.ids),
    )


@torch.inference_mode()
def collect(model, split, bs=6):
    target = WORK / f"guards-{split}.pt"
    if target.exists():
        raise FileExistsError(target)
    items = samples(data(split))
    start = time.perf_counter()
    info, store = [], {}
    for begin in range(0, len(items), bs):
        part = items[begin : begin + bs]
        width = len(part[-1].ids)
        x = tensors([r.ids for r in part], model.device)
        take = []
        for j, r in enumerate(part):
            positions = [(z, k) for z, k in r.events]
            # Reference tokens identify positions only.
            for z, role in positions:
                take.append((j, z - 1 + width - len(r.ids)))
                info.append((r.uid, r.group, role, z - 1))
        rows, cols = zip(*take)
        hooks = []
        for l in LAYERS:
            b = model.model.layers[l]
            for name, op in (
                ("ln1", b.self_attn.q_proj),
                ("head", b.self_attn.o_proj),
                ("ln2", b.mlp.gate_proj),
            ):
                label = (l, name)
                store.setdefault(label, [])

                def record(layer, args, label=label):
                    store[label].append(args[0][rows, cols].cpu().clone())

                hooks.append(op.register_forward_pre_hook(record))
        try:
            model.model(**x, use_cache=False)
        finally:
            for h in hooks:
                h.remove()
        if (begin // bs) % 5 == 0:
            print(
                split,
                begin + len(part),
                len(items),
                len(info),
                round(time.perf_counter() - start, 2),
                flush=True,
            )
    assert all(sum(map(len, v)) == len(info) for v in store.values())
    cache = {k: torch.cat(v) for k, v in store.items()}
    cache["info"] = info
    torch.save(cache, target)
    save(
        OUT / f"guards-{split}.json",
        dict(
            cases=len(items),
            positions=len(info),
            groups=Counter(c.group for c in items),
            roles=Counter(r[2] for r in info),
            layers=LAYERS,
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("splits", nargs="+")
    args = ap.parse_args()
    m = model_at()
    for split in args.splits:
        collect(m, split)
