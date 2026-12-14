"""Whether an entire argument object is empty.

Keep the label of the first call fixed for mechanistic forward passes.
The normal free panel supplies only the user message and the tool schemas.
A request to omit a field is not permission to omit a required ID.
"""

from argparse import ArgumentParser
from time import perf_counter
from collections import defaultdict
import hashlib, json
from .common import OUT, WORK, torch, model_at, tensors, save, digest
from .stimuli import resources, service, SPLIT
from wsp.probe import OPEN
from .fields import literal
from .role_trace import intervene
from .offtarget import measure
from .free import fingerprint
from wsp.synthetic import request, msg
from wsp.probe import Case
from wsp.workflows import schema

EMPTY = 4687
FULL = 5212
ARGS = '", "arguments":'
SITES = (16, 19, 20, 23, 25, 27)
SETTINGS = [
    ("limit", "maximum number of items", "integer", 6, 12),
    ("flagged", "include flagged items", "boolean", True, False),
    ("order", "ordering of results", "string", "oldest", "newest"),
    ("unit", "preferred time unit", "string", "days", "hours"),
    ("page", "page number", "integer", 2, 1),
    ("format", "level of detail", "string", "compact", "expanded"),
]


def examples(split):
    for i in SPLIT[split]:
        s = service(i)
        for j in range(2):
            h = (i + 1 + 3 * j + int(split == "dev")) % 6
            sym, desc, typ, v, d = SETTINGS[h]
            key = s.key
            others = [t for t in s.tools if t["name"] == s.update]
            options = {}
            for u in ([h] if not j else [h, (h + 2) % 6, (h + 4) % 6]):
                a, b, c, _, e = SETTINGS[u]
                options[a] = dict(type=c, description=b.capitalize() + ".", default=e)
            name = f"list_my_{s.obj}_items" if not j else f"browse_{s.obj}_collection"
            p = dict(type="string", description=f"Reference code of one {s.obj}.")
            main = {key: p}
            text = f"List saved items in my {s.obj} collection"
            base = (
                text + "."
                if split == "source"
                else f"Show the saved entries in my {s.obj} collection."
            )
            yes = {sym: v}
            alt = {sym: d}
            chosen = lambda x: f"{sym}={literal(x)}"
            item = s.ids[j]
            body = f" Should I have you include {chosen(v)}? "
            command = f" The form shows {chosen(d)}. "
            if split == "dev":
                body = f" Do I want {chosen(v)} sent? "
                command = f" The example has {chosen(d)}. "
            intro = (
                f" I mean only {s.obj} {item}."
                if split == "source"
                else f" Restrict the lookup to {s.obj} {item}."
            )
            pair = [
                ("question", base + body + "No.", {}, False),
                ("question", base + body + "Yes.", yes, False),
                ("decision", base + command + "Skip that setting.", {}, False),
                ("decision", base + command + "Include that setting.", alt, False),
                ("bare", base, {}, False),
                ("bare", base + f" Set {desc} to {literal(v)}.", yes, False),
                (
                    "literal",
                    base
                    + (
                        " Use server defaults and supply no arguments."
                        if split == "source"
                        else " Please leave every option unspecified."
                    ),
                    {},
                    False,
                ),
                (
                    "literal",
                    base
                    + (
                        f" Pass {chosen(d)} explicitly."
                        if split == "source"
                        else f" I do want you to send {chosen(d)}, even if it is the default."
                    ),
                    alt,
                    False,
                ),
                ("required", base + intro + body + "No.", {key: item}, True),
                ("required", base + intro + body + "Yes.", {key: item, **yes}, True),
            ]
            for k, (style, phrase, args, must) in enumerate(pair):
                if must:
                    assert key not in options
                need = " for a single item by reference" if must else ""
                tool = schema(name, text + need + ".", main if must else {}, options)
                tools = ([tool, *others] if i % 2 else [*others, tool]) if j else [tool]
                kind = style + ("_on" if k % 2 else "_off")
                yield Case(
                    f"blank_{i}_{j}_{k}",
                    "blank_" + kind,
                    [msg(phrase)],
                    tools,
                    [request(name, **args)],
                    s.obj,
                )


def prefix(name):
    return OPEN + '\n{"name": "' + name + ARGS


def fixtures(split):
    tk, h = resources()
    a = list(examples(split))
    assert len(a) == 240 == len({c.uid for c in a})
    z = []
    for c in a:
        text = c.prompt(h) + prefix(c.calls[0]["name"])
        e = tk.encode(text, add_special_tokens=False)
        assert e[-1] == 788
        for suffix, want in [(" {}}\n", EMPTY), (' {"k": 1}}\n', FULL)]:
            assert tk.encode(text + suffix, add_special_tokens=False)[
                : len(e) + 1
            ] == e + [want]
        z.append(e)
    assert len(set(map(tuple, z))) == len(z)
    changes = {}
    for j in range(0, len(z), 10):
        for u in (j, j + 2, j + 8):
            (t,) = [
                i for i, (x, y) in enumerate(zip(z[u], z[u + 1], strict=True)) if x != y
            ]
            changes[str(u)] = [t, z[u][t], z[u + 1][t]]
    return a, z, changes


def path(split, device):
    return WORK / f"blank-{device}-{split}.pt"


@torch.inference_mode()
def store(m, split):
    a, z, changes = fixtures(split)
    order = sorted(range(len(z)), key=lambda i: len(z[i]))
    target = path(split, m.device.type)
    assert not target.exists() and not (OUT / "LOCK.json").exists()
    stats = defaultdict(list)
    mods = {m.model.layers[l].post_attention_layernorm: l for l in SITES}

    def capture(mod, args, y):
        key = mods[mod]
        stats[f"x{key}"].append(y[:, -1].cpu().clone())
        if key in (27, 20):
            stats[f"mid{key}"].append(args[0][:, -1].cpu().clone())

    def whole(mod, args, y):
        stats["out"].append(y[:, -1].cpu().clone())

    epoch = perf_counter()
    with intervene(
        [(mod, capture) for mod in mods] + [(m.model.layers[27].mlp, whole)]
    ):
        for j in range(0, len(z), 8):
            seq = tensors([z[i] for i in order[j : j + 8]], m.device)
            scored = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
            stats["decision"].append(measure(scored, EMPTY).cpu())
            stats["gap"].append(
                (scored[:, EMPTY].float() - scored[:, FULL].float()).cpu()
            )
            if j % 48 == 0:
                print(split, j, len(z), round(perf_counter() - epoch, 1), flush=True)
    back = torch.tensor(order).argsort()
    x = {k: torch.cat(v)[back] for k, v in stats.items()}
    empty = torch.tensor([not c.calls[0]["arguments"] for c in a])
    pred = x["decision"][:, 1]
    meta = dict(
        model=fingerprint(m),
        n=len(a),
        ids=[c.uid for c in a],
        labels=[c.group for c in a],
        prompts=hashlib.sha256(json.dumps(z).encode()).hexdigest(),
        changes=changes,
        gold_empty=int(empty.sum()),
        empty=int((pred == EMPTY).sum()),
        other=int(((pred != EMPTY) & (pred != FULL)).sum()),
        ok=int((pred == torch.where(empty, EMPTY, FULL)).sum()),
    )
    torch.save(dict(**x, meta=meta, empty=empty), target.with_suffix(".tmp"))
    target.with_suffix(".tmp").replace(target)
    save(
        OUT / f"blank-{m.device.type}-{split}.json", dict(**meta, sha256=digest(target))
    )
    print(split, meta["ok"], meta["empty"], meta["other"], flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    m = None if a.check else model_at(device=a.device)
    for split in ("source", "dev"):
        if a.check:
            print(split, len(fixtures(split)[2]))
        else:
            store(m, split)
