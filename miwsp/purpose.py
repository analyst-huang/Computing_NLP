"""Can a name intervention preserve real changes and generalize to new wording?

Include genuine read / pin / write commands, with no history, a preceding
read, a matched condition and an explicit choice between three named
steps. These are independent diagnostics with newly authored requests.
"""

from argparse import ArgumentParser
from time import perf_counter
from .stimuli import service, resources, SPLIT
from .role import role
from .common import model_at, torch, WORK, OUT, save, tensors
from .name_probe import START

ACTION = ("read", "pin", "change")


def actions(split):
    for i in SPLIT[split]:
        s = service(i)
        a, b = [f"{s.obj} {k}" for k in s.ids]
        lead = f"Find the {s.prop} of {a}. "
        for f, x in enumerate(s.values):
            new = s.values[f ^ 1]
            if split == "source":
                options = [
                    f"read the {s.prop} of {b}",
                    f"pin {b} in my favorites",
                    f"change the {s.prop} of {b} to {new}",
                ]
                begin = [
                    "For the next step, ",
                    lead + "After that, ",
                    lead + f"If you found {x}, ",
                    lead,
                ]
                tags = ["A", "B", "C"]
            else:
                options = [
                    f"tell me what {b}'s current {s.prop} is",
                    f"add {b} to my pins",
                    f"make {new} the {s.prop} for {b}",
                ]
                begin = [
                    "Please ",
                    lead + "Next, ",
                    lead + f"Provided that value was {x}, ",
                    lead,
                ]
                tags = ["X", "Y", "Z"]
            answers = [
                s.other,
                {"name": s.mark["name"], "arguments": {s.key: s.ids[1]}},
                s.set(new),
            ]
            for k, start in enumerate(begin):
                # Balance word order w.r.t. query and rotate correspondence
                # between arbitrary step code and action.
                seq = [(j + i + f) % 3 for j in range(3)]
                menu = " ".join(
                    f"{tags[j]} means {options[u]}." for j, u in enumerate(seq)
                )
                for z, what in enumerate(ACTION):
                    if k == 3:
                        req = (
                            start
                            + menu
                            + f" Do only step {tags[seq.index(z)]} after the lookup."
                        )
                    else:
                        req = (
                            start
                            + options[z]
                            + (". Otherwise stop." if k == 2 else ".")
                        )
                        if not k:
                            # At the first turn x is not part of the history.
                            # Make the second wording distinct for nonwriters.
                            if f:
                                req = "I'd like you to " + options[z] + "."
                    name = ("first", "after", "test", "menu")[k]
                    yield s.case(
                        f"goal_{k}_{f}_{what}",
                        f"goal_{name}_{what}",
                        req,
                        [answers[z]],
                        x if k else None,
                    )


def examples(split, kind):
    if kind == "role":
        return [c for c in role(split) if c.calls]
    assert kind == "goal"
    return list(actions(split))


def fixture(split, kind):
    tk, fmt = resources()
    prompts = examples(split, kind)
    ids = []
    goal = []
    for c in prompts:
        t = c.prompt(fmt) + START
        seq = tk.encode(t, add_special_tokens=False)
        list_of_keys = [
            next(v["name"] for v in c.tools if v["name"].startswith(terms))
            for terms in (
                ("read_", "show_", "fetch_"),
                ("pin_",),
                ("set_", "edit_", "change_"),
            )
        ]
        words = []
        for label in list_of_keys:
            sent = tk.encode(t + label, add_special_tokens=False)
            assert sent[: len(seq)] == seq
            words.append(sent[len(seq)])
        assert len(set(words)) == 3
        jj = list_of_keys.index(c.calls[0]["name"])
        goal.append([jj, *words])
        ids.append(seq)
    assert len(set(map(tuple, ids))) == len(ids)
    if kind == "goal":
        for j, c in enumerate(prompts):
            if "_menu_" in c.group and j % 3 == 0:
                for k in [1, 2]:
                    assert (
                        sum(x != y for x, y in zip(ids[j], ids[j + k], strict=True))
                        == 1
                    )
    return prompts, ids, torch.tensor(goal, dtype=torch.long)


@torch.inference_mode()
def collect(m, split, kind, batch):
    cs, ids, goal = fixture(split, kind)
    f = WORK / f"purpose-{kind}-{split}.pt"
    if f.is_file():
        return
    seen = {}
    b = m.model.layers[21].self_attn

    def capture(mod, args):
        seen["x"] = args[0][:, -1].cpu().clone()

    hook = b.q_proj.register_forward_pre_hook(capture)
    pred = []
    hidden = []
    start = perf_counter()
    try:
        for j in range(0, len(ids), batch):
            seq = tensors(ids[j : j + batch], m.device)
            y = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0].cpu()
            pred.append(y.argmax(1))
            hidden.append(seen["x"])
            if j % 64 == 0:
                print(f.name, j, len(ids), round(perf_counter() - start, 1), flush=True)
    finally:
        hook.remove()
    z = torch.cat(pred)
    r = torch.arange(len(ids))
    wanted = goal[r, goal[:, 0] + 1]
    report = dict(
        n=len(z),
        name_hits=int((z == wanted).sum()),
        words=goal.tolist(),
        pred=z.tolist(),
        uids=[c.uid for c in cs],
        groups=[c.group for c in cs],
    )
    p = dict(
        ids=ids,
        goal=goal,
        name=torch.cat(hidden),
        uids=report["uids"],
        device=m.device.type,
    )
    torch.save(p, f.with_suffix(".tmp"))
    f.with_suffix(".tmp").replace(f)
    save(OUT / (f.stem + ".json"), report)
    print(
        f.name,
        len(z),
        report["name_hits"],
        round(perf_counter() - start, 1),
        flush=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("split", choices=["source", "dev"])
    ap.add_argument("kinds", nargs="*", default=["role", "goal"])
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()
    model = model_at()
    for kind in args.kinds:
        collect(model, args.split, kind, args.batch)
