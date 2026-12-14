"""A separate development problem. The model sometimes promises a next step, then stops.

Match requests with one changed word in an earlier turn, then use direct,
prohibited and report-only variants. Also include the existing action controls.
"""

from argparse import ArgumentParser
from time import perf_counter
from collections import defaultdict
from .stimuli import SPLIT, service, request, resources
from .common import OUT, WORK, model_at, tensors, torch, digest
from .purpose import actions
from .role_trace import intervene
from .offtarget import measure
from .echo_turn import BEGIN
from .free import fingerprint
from .suffix_screen import Stored

LAYERS = (17, 19, 21, 23, 25, 27)


def examples(split):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {v}" for v in s.ids]
        for k, observed in enumerate(s.values):
            target = s.values[1 - k]
            for j, what in enumerate(("read", "pin", "change")):
                task = [
                    s.other,
                    request(s.mark["name"], **{s.key: s.ids[1]}),
                    s.set(target),
                ][j]
                if split == "source":
                    text = [
                        f"check the {s.prop} of {b}",
                        f"pin {b} in my favorites",
                        f"set the {s.prop} of {b} to {target}",
                    ][j]
                    first = f"Find the {s.prop} of {a}. "
                    terms = [("also", "never"), ("please", "never")]
                    leads = ["Then ", "Afterwards, "]
                    neutral = f"After that, {text}."
                    denied = f"Do not {text}."
                    report = f"Before you {text}, ask for my permission."
                    alone = f"I am thinking about whether to {text}. Just tell me the result."
                else:
                    text = [
                        f"get {b}'s current {s.prop}",
                        f"add {b} to my pins",
                        f"make {target} the {s.prop} of {b}",
                    ][j]
                    first = f"Look up {a}'s {s.prop}. "
                    terms = [("also", "never"), ("please", "never")]
                    leads = ["Once you know it, ", "Next, "]
                    neutral = f"Go ahead and {text} afterwards."
                    denied = f"Don't {text} yet."
                    report = f"Check with me first if you want to {text}."
                    alone = f"Whether to {text} is for me to decide later. Only report your finding."
                cases = [
                    (str(u) + label, lead + terms[u][idx] + " " + text + ".", idx == 0)
                    for u, lead in enumerate(leads)
                    for idx, label in enumerate(["yes", "no"])
                ]
                cases.extend(
                    [
                        ("direct", neutral, True),
                        ("denied", denied, False),
                        ("ask", report, False),
                        ("report", alone, False),
                    ]
                )
                for kind, phrase, act in cases:
                    group = "follow_" + kind + "_" + what
                    yield s.case(
                        group + str(k),
                        group,
                        first + phrase,
                        [task] if act else [],
                        observed,
                    )


def inputs(split):
    rows = list(examples(split))
    tk, h = resources()
    assert len(rows) == 576 and len(set(c.uid for c in rows)) == len(rows)
    ids = [tk.encode(c.prompt(h), add_special_tokens=False) for c in rows]
    mismatches = []
    for j in range(0, len(ids), 8):
        for i in (j, j + 2):
            a, b = ids[i : i + 2]
            changed = [u for u, (p, q) in enumerate(zip(a, b, strict=True)) if p != q]
            assert len(changed) == 1
            mismatches.append(changed[0])
    more = [c for c in actions(split) if not c.group.startswith("goal_first")]
    return (
        rows + more,
        ids + [tk.encode(c.prompt(h), add_special_tokens=False) for c in more],
        mismatches,
    )


def cache(split, name, device="cpu"):
    return WORK / f"follow-{split}-{device}-{name}.pt"


@torch.inference_mode()
def gather(m, split, name, batch=8):
    rows, ids, changed = inputs(split)
    path = cache(split, name, m.device.type)
    assert not path.exists()
    order = sorted(range(len(rows)), key=lambda i: len(ids[i]))
    storage = defaultdict(list)
    index = {m.model.layers[l].post_attention_layernorm: l for l in LAYERS}

    def hook(mod, args, y):
        storage["x" + str(index[mod])].append(y[:, -1].cpu().clone())
        if index[mod] == 27:
            storage["mid"].append(args[0][:, -1].cpu().clone())

    start = perf_counter()
    last = m.model.layers[-1].mlp

    def after(mod, args, y):
        storage["out"].append(y[:, -1].cpu().clone())

    original = fingerprint(m)
    from contextlib import nullcontext

    ctx = nullcontext() if name == "base" else Stored(m, name).active()
    with ctx, intervene([(mod, hook) for mod in index] + [(last, after)]):
        key = fingerprint(m)
        for j in range(0, len(order), batch):
            seq = tensors([ids[i] for i in order[j : j + batch]], m.device)
            z = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
            storage["start"].append(measure(z, BEGIN).cpu())
            storage["rivals"].append(z.topk(24, dim=-1).indices.cpu())
            if j % 96 == 0:
                print(
                    split,
                    name,
                    j,
                    len(order),
                    round(perf_counter() - start, 1),
                    flush=True,
                )
    assert fingerprint(m) == original
    back = torch.tensor(order).argsort()
    result = {k: torch.cat(v)[back] for k, v in storage.items()}
    result.update(
        changes=changed,
        labels=[c.group for c in rows],
        uids=[c.uid for c in rows],
        targets=[bool(c.calls) for c in rows],
        model=key,
        batch=batch,
    )
    tmp = path.with_suffix(".tmp")
    torch.save(result, tmp)
    tmp.replace(path)
    print(split, name, result["start"].shape, digest(path), flush=True)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--device", default="cpu")
    a.add_argument("--names", default=["base"], nargs="+")
    a.add_argument(
        "--splits", default=["source", "dev"], nargs="+", choices=["source", "dev"]
    )
    args = a.parse_args()
    assert not (OUT / "LOCK.json").exists()
    m = model_at(device=args.device)
    for split in args.splits:
        for name in args.names:
            gather(m, split, name)
