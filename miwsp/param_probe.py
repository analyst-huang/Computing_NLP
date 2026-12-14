"""User-specified values versus server-side defaults, on invented APIs.

The same quoted ID is already present in every diagnostic prefix. The task
is whether to stop there, not whether to predict the ID. Also use independent
complete generations. Masks, read vectors and scores in this file have no
access to the benchmark or xLAM. The broad suite is paired by schema but
has variable-length utterances; it is not a token-aligned intervention.
"""

from collections import defaultdict
from argparse import ArgumentParser
from functools import lru_cache
from time import perf_counter
import hashlib, json
from .common import OUT, WORK, model_at, torch, save, tensors
from .stimuli import SPLIT, service, resources
from .fields import END_QUOTED, CONTINUE_QUOTED, prefix, request, msg, Case, schema
from .offtarget import measure


def candidates(split):
    for i in SPLIT[split]:
        s = service(i)
        code = f"L{i+703}"
        x, y = s.values
        props = {
            s.prop: dict(type="string", description=f"Filter by {s.prop}.", default=x),
            "max_count": dict(
                type="integer", description="Number of records to return.", default=25
            ),
            "direction": dict(
                type="string",
                description="Time order, newest or oldest.",
                default="newest",
            ),
            "include_notes": dict(
                type="boolean",
                description="Include private notes in results.",
                default=False,
            ),
        }
        key = s.key
        name = f"{s.obj}_activity"
        desc = f"Retrieve recent activity for a {s.obj} by ID. Unset fields are supplied by the service."
        required = {key: dict(type="string", description=f"Public ID for the {s.obj}.")}
        mandatory = {key: code}

        def serve(mode):
            a = dict(required)
            b = {k: dict(v) for k, v in props.items()}
            if mode == "short":
                b = {s.prop: b[s.prop]}
            if mode == "required":
                a["direction"] = b.pop("direction")
                del a["direction"]["default"]
            if mode == "plain":
                for v in b.values():
                    v.pop("default")
            if mode == "prose":
                for v in b.values():
                    value = v.pop("default")
                    v["description"] += f" Default value is {json.dumps(value)}."
            fn = schema(name, desc, a, b)
            other = [t for t in s.tools if t["name"] == s.lookup["name"]]
            return [fn] + other if i % 2 else other + [fn]

        prompt = (
            f"Please look up recent activity for the {s.obj} {code}."
            if split == "source"
            else f"I need the activity log of {s.obj} {code}."
        )
        # Eight schema-matched pairs per domain, in end/continue order.
        rules = [
            ("basic", "short", "", f" Filter by {s.prop} {y}.", {s.prop: y}),
            (
                "explicit",
                "many",
                "",
                " I need the oldest records first.",
                {"direction": "oldest"},
            ),
            (
                "literal",
                "many",
                " Choose the default settings on the server. Do not send any optional settings.",
                f" Specify {s.prop}={x} explicitly.",
                {s.prop: x},
            ),
            ("plain", "plain", "", " Return 7 records.", {"max_count": 7}),
            ("notes", "prose", "", " Include the notes too.", {"include_notes": True}),
            (
                "count",
                "many",
                " Send only the identifier.",
                " Send max_count=25 even if it is the default.",
                {"max_count": 25},
            ),
            (
                "mention",
                "many",
                f" I know {s.prop} can be {y}. Leave all filters unspecified.",
                f" Filter by {s.prop} {y} and return 8 records.",
                {s.prop: y, "max_count": 8},
            ),
            (
                "required",
                "many",
                "",
                " Return the newest first.",
                {"direction": "newest"},
            ),
        ]
        for j, (tag, mode, noop, go, add) in enumerate(rules):
            for end in (True, False):
                keys = mandatory if end else {**mandatory, **add}
                opts = serve("required" if tag == "required" and not end else mode)
                extra = noop if end else go
                # Distinguish identical questions under the same service set.
                if tag == "required" and end:
                    extra = " Leave any extra options to the server."
                if j in (2, 6) and split == "dev":
                    extra = extra.replace("Filter by", "Restrict results to").replace(
                        "explicitly", "in the request"
                    )
                group = tag + ("_end" if end else "_more")
                yield Case(
                    f"param_{i}_{group}",
                    group,
                    [msg(prompt + extra)],
                    opts,
                    [request(name, **keys)],
                    s.obj,
                )


def prompts(split):
    t, h = resources()
    cs = list(candidates(split))
    texts = [c.prompt(h) for c in cs]
    assert len(set(texts)) == len(cs) == 192
    seq = []
    for c, a in zip(cs, texts):
        b = t.encode(a + prefix(c), add_special_tokens=False)
        full = t.encode(a + c.answer(), add_special_tokens=False)
        assert full[: len(b)] == b
        assert full[len(b)] == (
            END_QUOTED if len(c.calls[0]["arguments"]) == 1 else CONTINUE_QUOTED
        )
        seq.append(b)
    return cs, seq


def sha(seq):
    return hashlib.sha256(json.dumps(seq, ensure_ascii=False).encode()).hexdigest()


@lru_cache(maxsize=2)
def bank(split):
    cs, seq = prompts(split)
    d = torch.load(WORK / f"param-{split}.pt", weights_only=True, mmap=True)
    assert d["hash"] == sha(seq) and [c.uid for c in cs] == d["ids"]
    return d


@torch.inference_mode()
def run(m, split):
    dst = WORK / f"param-{split}.pt"
    cs, seq = prompts(split)
    if not dst.exists():
        layers = range(14, 28)
        t = perf_counter()
        order = sorted(range(len(cs)), key=lambda j: len(seq[j]))
        cache = defaultdict(list)
        prefix = []
        for i in layers:
            b = m.model.layers[i]

            def before(mod, args, j=i):
                cache[f"x{j}"].append(args[0][:, -1].cpu().clone())

            def heads(mod, args, j=i):
                cache[f"h{j}"].append(args[0][:, -1].cpu().clone())

            prefix.extend(
                [
                    b.mlp.gate_proj.register_forward_pre_hook(before),
                    b.self_attn.o_proj.register_forward_pre_hook(heads),
                ]
            )
        try:
            for j in range(0, len(seq), 8):
                x = tensors([seq[k] for k in order[j : j + 8]], m.device)
                pred = m(**x, use_cache=False, logits_to_keep=1).logits[:, 0].float()
                cache["score"].append(measure(pred, END_QUOTED).cpu())
                cache["margin"].append(
                    (pred[:, END_QUOTED] - pred[:, CONTINUE_QUOTED]).cpu()
                )
                if j % 32 == 0:
                    print(split, j, round(perf_counter() - t, 1), flush=True)
        finally:
            for v in prefix:
                v.remove()
        inv = torch.tensor(order).argsort()
        obj = {k: torch.cat(v)[inv] for k, v in cache.items()}
        obj.update(hash=sha(seq), ids=[c.uid for c in cs])
        torch.save(obj, dst)
    z = bank(split)
    table = defaultdict(list)
    for c, s, a in zip(cs, z["score"], z["margin"]):
        table[c.group].append([int(s[1]), float(a)])
    result = {
        k: dict(
            n=len(rows),
            end=sum(j == END_QUOTED for j, _ in rows),
            comma=sum(j == CONTINUE_QUOTED for j, _ in rows),
            mean=sum(v for _, v in rows) / len(rows),
        )
        for k, rows in table.items()
    }
    save(OUT / f"param-{split}.json", dict(sha256=z["hash"], results=result))
    print(split, {k: v["end"] for k, v in result.items()}, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("splits", nargs="+")
    args = ap.parse_args()
    for s in args.splits:
        prompts(s)
    m = model_at()
    for s in args.splits:
        run(m, s)
