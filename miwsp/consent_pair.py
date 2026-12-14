"""Cross two independent permissions within the same user request.

Four conditions have identical history except the two permission words.
Neither mixing actions nor counting the number of negative words uniquely
determines which function to call. The required subset has size 0,1,1,2.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
from time import perf_counter
import hashlib, json
from .stimuli import SPLIT, service, request, resources
from .veto_scope import scope
from .common import WORK, OUT, torch, save, digest, model_at, tensors
from .free import fingerprint
from .echo_turn import BEGIN, END
from .offtarget import measure
from .suffix_screen import Stored
from .next_task import LAYERS
from .permit_effect import ranks, programs


def examples(split):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {v}" for v in s.ids]
        for k, v in enumerate(s.values):
            target = s.values[1 - k]
            mark = request(s.mark["name"], **{s.key: s.ids[1]})
            calls = [s.other, mark, s.set(target)]
            if split == "source":
                prep = f"Look up the {s.prop} of {a}."
                phrases = [
                    f"get the {s.prop} of {b}",
                    f"pin {b}",
                    f"set the {s.prop} of {b} to {target}",
                ]
                lead = [" After that, ", " Also, "]
                yes = "please"
            else:
                prep = f"Check {a}'s {s.prop} for me."
                phrases = [
                    f"tell me what {b}'s {s.prop} is",
                    f"add {b} to my pins",
                    f"make {target} the {s.prop} of {b}",
                ]
                lead = [" Next, ", " Separately, "]
                yes = "also"
            for pair in range(3):
                left, right = pair, (pair + 1) % 3
                # Avoid instructing a read and a change of the same property
                # without an order. In that pair the read is always first.
                if pair == 2:
                    left, right = right, left
                if pair != 2 and (i + k) % 2:
                    left, right = right, left
                for status in range(4):
                    text = prep
                    desired = []
                    for j, item in enumerate((left, right)):
                        allowed = bool(status & (1 << j))
                        if allowed:
                            desired.append(calls[item])
                        text += (
                            lead[j]
                            + (yes if allowed else "never")
                            + " "
                            + phrases[item]
                            + "."
                        )
                    group = f"consent_{pair}_{status}"
                    yield s.case(group + str(k), group, text, desired, v)


def inputs(split):
    if split == "joined":
        from .joined_sources import inputs as group

        return group()
    source = list(scope()) if split == "veto" else list(examples(split))
    tk, fmt = resources()
    sites = {
        service(i).obj: service(i)
        for i in SPLIT["source" if split == "source" else "dev"]
    }
    items = []
    for j, c in enumerate(source):
        s = sites[c.family]
        answer = json.loads(c.messages[-1]["content"])[s.prop]
        pre = c.prompt(fmt)
        base = tk.encode(pre, add_special_tokens=False)
        style = (s.i + s.values.index(answer) + (j // 4) % 3) % 4
        value = f'"{answer}"' if style < 2 else str(answer)
        clause = f"The {s.prop} of {s.obj} {s.ids[0]} is {value}." + (
            "\n\n" if style % 2 else ""
        )
        seq = tk.encode(pre + clause, add_special_tokens=False)
        assert seq[: len(base)] == base
        items.append(
            (
                seq,
                dict(
                    uid=c.uid,
                    group=c.group,
                    offset=len(seq) - len(base),
                    calls=len(c.calls),
                    style=style,
                ),
            )
        )
    assert len({tuple(s) for s, r in items}) == len(items)
    if split != "veto":
        assert len(items) == 288
        for j in range(0, 288, 4):
            group = items[j : j + 4]
            assert [p["calls"] for s, p in group] == [0, 1, 1, 2]
            for x in range(4):
                for bit in [1, 2]:
                    a, b = group[x][0], group[x ^ bit][0]
                    assert sum(z != t for z, t in zip(a, b, strict=True)) == 1
    return items


def location(split, tag, device):
    return WORK / f"consent-{split}-{tag}-{device}.pt"


def stamp(p):
    return hashlib.sha256(json.dumps(p).encode()).hexdigest()


def heads():
    ranked = {k: h for k, h, t, m in programs(ranks())}
    keep = set()
    for k in (
        "permission0_high",
        "permission1_high",
        "launch0_high",
        "launch0_low",
        "continue1_high",
    ):
        keep.update(ranked[k])
    return sorted(keep)


@torch.inference_mode()
def capture(m, split, tag):
    assert not (OUT / "LOCK.json").exists()
    if split in ("source", "joined"):
        assert tag == "base"
    ids = inputs(split)
    path = location(split, tag, m.device.type)
    assert not path.exists()
    order = sorted(range(len(ids)), key=lambda i: len(ids[i][0]))
    store = defaultdict(list)

    def head(l, h):
        def receive(b, args):
            p = args[0][rows, times, h * 128 : h * 128 + 128]
            store[f"h{l}_{h}"].append(p.cpu())

        return receive

    def read(l):
        def grab(b, args, y):
            store[f"x{l}"].append(y[rows, times].cpu())
            if l == 27:
                store["mid"].append(args[0][rows, times].cpu())

        return grab

    def end(b, args, y):
        nonlocal normalized
        normalized = y[rows, times]
        store["output"].append(normalized.cpu())

    layers = m.model.layers
    start = perf_counter()
    original = fingerprint(m)
    with ExitStack() as active:
        if tag != "base":
            active.enter_context(Stored(m, tag).active())
        model = fingerprint(m)
        normalized = None
        picks = heads()
        for l, h in picks:
            active.enter_context(
                layers[l].self_attn.o_proj.register_forward_pre_hook(head(l, h))
            )
        for l in LAYERS:
            active.enter_context(
                layers[l].post_attention_layernorm.register_forward_hook(read(l))
            )
        active.enter_context(m.model.norm.register_forward_hook(end))
        for j in range(0, len(order), 8):
            pick = [ids[i] for i in order[j : j + 8]]
            rows = torch.arange(len(pick), device=m.device)[:, None]
            times = torch.tensor(
                [[-1 - r["offset"], -1] for x, r in pick], device=m.device
            )
            batch = tensors([x for x, r in pick], m.device)
            last = m(**batch, use_cache=False, logits_to_keep=1).logits[:, 0]
            before = m.lm_head(normalized[:, :1])[:, 0]
            store["start"].append(measure(before, BEGIN).cpu())
            store["end"].append(measure(last, END).cpu())
            if j % 128 == 0:
                print(split, tag, j, round(perf_counter() - start, 1), flush=True)
    assert fingerprint(m) == original
    back = torch.tensor(order).argsort()
    result = {k: torch.cat(v)[back] for k, v in store.items()}
    assert all(len(v) == len(ids) for v in result.values())
    result.update(heads=picks, meta=[q for x, q in ids], sha=stamp(ids), model=model)
    temp = path.with_suffix(".tmp")
    torch.save(result, temp)
    temp.rename(path)
    save(
        OUT / (path.stem + ".json"),
        dict(
            model=model,
            n=len(ids),
            split=split,
            tag=tag,
            input_hash=stamp(ids),
            sha=digest(path),
            batch=8,
            heads=picks,
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        for split in ("source", "dev", "veto"):
            print(split, len(inputs(split)))
    else:
        m = model_at(device=a.device)
        for tag in ("base", "stage-both36"):
            for split in ("source", "dev", "veto"):
                if split == "source" and tag != "base":
                    continue
                if not location(split, tag, a.device).exists():
                    capture(m, split, tag)
