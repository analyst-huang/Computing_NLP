"""Read authorization at the end of a declarative reply.

A canonical shared sentence makes changing the authorization a one-word
intervention at either time. On dev also use the first period in *actual*
free responses. No such prefix is inserted for any production generation.
"""

from argparse import ArgumentParser
from contextlib import nullcontext
from collections import defaultdict, Counter
from time import perf_counter
import json, hashlib
from .common import WORK, OUT, torch, save, digest, model_at, tensors
from .stimuli import resources, service, SPLIT
from .next_task import inputs, LAYERS
from .echo_real import cut
from .echo_turn import END, BEGIN
from .suffix_screen import Stored
from .offtarget import measure
from .free import probe_path, fingerprint
from .role_trace import intervene


def artificial(split):
    cs, ids, changes = inputs(split)
    tk, h = resources()
    catalog = {service(i).obj: service(i) for i in SPLIT[split]}
    items = []
    for j, (c, pre) in enumerate(zip(cs, ids, strict=True)):
        s = catalog[c.family]
        prop = s.prop
        value = json.loads(c.messages[-1]["content"])[prop]
        a = f"{s.obj} {s.ids[0]}"
        # Balance punctuation over service, value and intended action.
        k = (
            s.i
            + s.values.index(value)
            + ["read", "pin", "change"].index(c.group.split("_")[-1])
        )
        style = k % 4
        text = [
            f'The {prop} of {a} is "{value}".',
            f'The {prop} of {a} is "{value}".\n\n',
            f"The {prop} of {a} is {value}.",
            f"The {prop} of {a} is {value}.\n\n",
        ][style]
        extra = tk.encode(text, add_special_tokens=False)
        assert pre + extra == tk.encode(c.prompt(h) + text, add_special_tokens=False)
        info = dict(
            uid=c.uid, group=c.group, want=bool(c.calls), style=style, offset=len(extra)
        )
        items.append((pre + extra, info))
    for a, t in zip([j for j in range(576) if j % 8 in (0, 2)], changes, strict=True):
        x, y = items[a][0], items[a + 1][0]
        assert [i for i, (q, w) in enumerate(zip(x, y, strict=True)) if q != w] == [t]
    # Two construction controls reuse the exact pin request on each service
    # and outcome. Preserve the label-specific weighting and audit explicitly.
    prompts = defaultdict(list)
    for z, t in items:
        prompts[tuple(z)].append(t["group"])
    repeated = [x for x in prompts.values() if len(x) > 1]
    assert len(items) == 792 and len(repeated) == (24 if split == "source" else 0)
    assert all(x == ["follow_direct_pin", "goal_after_pin"] for x in repeated)
    return items


def actual(tag):
    tk, fmt = resources()
    cs, ids, changes = inputs("dev")

    def rows(panel):
        f = probe_path(tag, panel, "cuda")
        ref = json.loads((OUT / f"free-cuda-{tag}--{panel}.json").read_text())
        assert digest(f) == ref["output_sha256"]
        return list(map(json.loads, f.read_text().splitlines()))

    answers = rows("follow") + [
        v for v in rows("goal") if not v["group"].startswith("goal_first")
    ]
    items = []
    for j, (c, z, r) in enumerate(zip(cs, ids, answers, strict=True)):
        assert r["uid"] == c.uid
        step = cut(tk, r)
        if not step:
            continue
        x, n = step
        if j < 576 and j % 8 < 4:
            a, b = z, ids[j ^ 1]
            assert sum(s != t for s, t in zip(a, b, strict=True)) == 1
        part = dict(
            uid=c.uid,
            group=c.group,
            want=bool(c.calls),
            nxt=n,
            offset=len(x),
            call=r["any"],
            state=r["status"],
        )
        items.append((z + x, dict(**part, donor=False)))
        if j < 576 and j % 8 < 4:
            items.append((ids[j ^ 1] + x, dict(**part, donor=True)))
    return items


def path(label, device="cpu"):
    return WORK / f"late-permit-{label}-{device}.pt"


@torch.inference_mode()
def gather(m, label, *, provided=None, physical_tag=None):
    natural = label.startswith("free-")
    tag = label.removeprefix("free-") if natural else "base"
    if provided is None:
        assert physical_tag is None
        items = actual(tag) if natural else artificial(label)
    else:
        assert natural and label == "free-scope-" + physical_tag and provided
        tag = physical_tag
        items = provided
    f = path(label, m.device.type)
    assert not f.exists() and not (OUT / "LOCK.json").exists()
    order = sorted(range(len(items)), key=lambda i: len(items[i][0]))
    dest = defaultdict(list)
    mods = {m.model.layers[i].post_attention_layernorm: i for i in LAYERS}

    def late(module, args, y):
        key = mods[module]
        dest["x" + str(key)].append(y[:, -1].cpu().clone())
        if key == 27:
            dest["mid"].append(args[0][:, -1].cpu().clone())

    def finish(module, args, y):
        dest["out"].append(y[:, -1].cpu().clone())

    start = perf_counter()
    before = fingerprint(m)
    ctx = nullcontext() if tag == "base" else Stored(m, tag).active()
    with ctx, intervene(
        [(mod, late) for mod in mods] + [(m.model.layers[-1].mlp, finish)]
    ):
        model = fingerprint(m)
        for i in range(0, len(order), 8):
            chosen = order[i : i + 8]
            z = tensors([items[j][0] for j in chosen], m.device)
            out = m(**z, use_cache=False, logits_to_keep=1).logits[:, 0]
            dest["end"].append(measure(out, END).cpu())
            dest["begin"].append(measure(out, BEGIN).cpu())
            dest["rivals"].append(out.topk(24, dim=-1).indices.cpu())
            if i % 96 == 0:
                print(
                    label, i, len(order), round(perf_counter() - start, 1), flush=True
                )
    assert fingerprint(m) == before
    back = torch.tensor(order).argsort()
    values = {k: torch.cat(v)[back] for k, v in dest.items()}
    details = [d for x, d in items]
    h = hashlib.sha256(json.dumps(items).encode()).hexdigest()
    torch.save(
        dict(**values, records=details, model=model, stimuli=h), f.with_suffix(".tmp")
    )
    f.with_suffix(".tmp").replace(f)
    d = dict(
        n=len(items),
        sha256=digest(f),
        model=model,
        stimuli=h,
        groups=Counter(r["group"] for r in details),
        batch=8,
    )
    if natural:
        main = [i for i, r in enumerate(details) if not r["donor"]]
        same = values["end"][main, 1] == torch.tensor([details[i]["nxt"] for i in main])
        d.update(natural=len(main), replay=int(same.sum()))
    save(OUT / f"late-permit-{label}-{m.device.type}.json", d)
    print(label, d["n"], h, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "labels",
        nargs="+",
        choices=["source", "dev", "free-base", "free-stage-send", "free-stage-both36"],
    )
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    m = None if a.check else model_at(device=a.device)
    for label in a.labels:
        if not a.check:
            gather(m, label)
        else:
            d = actual(label[5:]) if label.startswith("free-") else artificial(label)
            print(label, len(d))
