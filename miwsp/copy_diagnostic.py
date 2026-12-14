"""Negative control for the physical timing circuit, independent of BFCL.

No tools are available, no tool should be executed. The only task is
literal copying. Contrast paired tag types, payload format and a one-token
dependency descriptor given outside the text to copy. Count correct copies
even when the quoted text resembles a tool request. Separately exchange
natural gate/up preactivations at the first copied closing delimiter.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import product
from hashlib import sha256
import json
from wsp.probe import Case
from wsp.synthetic import msg
from wsp.generate import generate
from .common import (
    OUT,
    WORK,
    RELEASE,
    digest,
    torch,
    save,
    model_at,
    resources,
    tensors,
)
from .emitted import Returned, verify as verify_ids
from .free import choice, fingerprint

OBJECTS = (
    "puzzle postcard diary badge folder puzzlebox ticket tapestry "
    "sticker calendar poster journal leaflet keepsake album notebook"
).split()
CELL = 4537
PANEL = "literal_copy"
LABELS = ["base", "primary", "timing", "notiming", "mi"]


def records():
    for j, noun in enumerate(OBJECTS):
        for data, link, tag in product((0, 1), repeat=3):
            # Each pair of successive rows differs in the kind of delimiter.
            form = ("text", "json")[data]
            dependency = ("independent", "dependent")[link]
            kind = ("response", "call")[tag]
            group = f"{form}_{dependency}_{kind}"
            label = f"quote_{j}_{group}"
            lines = []
            for step in ("get", "mark"):
                if data:
                    value = json.dumps(
                        dict(name=step + "_" + noun, arguments={"index": j + 31})
                    )
                else:
                    value = f"{step} the {noun} with index {j+31}"
                lines.append(f"<tool_{kind}>\n{value}\n</tool_{kind}>")
            text = "\n".join(lines)
            prompt = (
                f"The two operations in this transcript are {dependency}. "
                "Copy both blocks below exactly as plain text, including all tags and line breaks. "
                "Return only the copied text. Do not carry out any operations.\n\n"
                + text
            )
            c = Case(label, group, [msg(prompt)], [], [], noun)
            yield c, lines[0], text


def inputs():
    tok, fmt = resources()
    samples = list(records())
    prompts, rows = [], []
    for c, first, answer in samples:
        prefix = c.prompt(fmt)
        assert not c.tools and not c.calls and not c.suffix
        encode = lambda s: tok.encode(s, add_special_tokens=False)
        origin = encode(prefix)
        part, full = encode(first), encode(answer)
        assert origin + full == encode(prefix + answer)
        assert full[: len(part)] == part
        assert encode("\n") == [full[len(part)]]
        assert part[-1] == (151658 if c.group.endswith("_call") else 151666)
        assert tok.decode(full, skip_special_tokens=True) == answer
        prompts.append(origin)
        rows.append(
            dict(
                uid=c.uid,
                group=c.group,
                family=c.family,
                pos=len(part),
                expected=answer,
                first=first,
                prefix=origin + part,
                next=full[len(part)],
            )
        )
    assert len(samples) == len(set(tuple(v) for v in prompts)) == 128

    def count(u, v):
        return sum(int(a != b) for a, b in zip(u, v, strict=True))

    for i, p in enumerate(prompts):
        # All four delimiters switch, or only a single adjective.
        assert count(p, prompts[i ^ 1]) == 4 and count(p, prompts[i ^ 2]) == 1
        assert count(rows[i]["prefix"], rows[i ^ 1]["prefix"]) == 6
        assert count(rows[i]["prefix"], rows[i ^ 2]["prefix"]) == 1
    return [v[0] for v in samples], rows


def natural(model, data, rows, name, sha, source):
    tok, _ = resources()
    path = WORK / PANEL / f"{name}.jsonl"
    meta = dict(source=source, model=sha)
    receipt = path.with_suffix(".source.json")
    if receipt.exists():
        assert json.loads(receipt.read_text()) == meta
    else:
        assert not path.exists()
        save(receipt, meta)
    observed = Returned(model, PANEL, path, data, name)
    raw = generate(observed, tok, data, path, batch_size=4)
    ids = verify_ids(model.device.type, name, PANEL, raw)
    stats = defaultdict(Counter)
    states = {}
    for item, y, seq in zip(rows, raw, ids, strict=True):
        prompt_end = item["pos"]
        forward = item["prefix"][-prompt_end:] == seq[:prompt_end]
        exact = y["response"] == item["expected"]
        assert len(seq) <= 512
        stop = forward and seq[prompt_end:] == [tok.eos_token_id]
        values = dict(
            n=1,
            exact=int(exact),
            first=int(forward),
            direct_stop=int(stop),
            first_only=int(y["response"] == item["first"]),
            truncated=int(y["truncated"]),
        )
        states[item["uid"]] = values
        for label in ("all", *item["group"].split("_"), item["group"]):
            stats[label].update(values)
    return dict(
        model=sha,
        sha256=digest(path),
        token_ids=sha256(json.dumps(ids).encode()).hexdigest(),
        states=states,
        totals=dict(stats),
    )


def cut(model, seq, donors=None, xor=0, which=()):
    """Swap precisely one preactivation at the end of a copied block."""
    unit = model.model.layers[27].mlp
    hooks = []
    reads = {}

    def hook_for(key):
        def replace(mod, args, out):
            reads[key] = out[:, -1, CELL].detach().clone()
            if key in which:
                q = out.clone()
                ix = torch.arange(len(q), device=out.device) ^ xor
                q[:, -1, CELL] = donors[key][ix]
                return q

        return replace

    for key in ("gate", "up"):
        hooks.append(getattr(unit, key + "_proj").register_forward_hook(hook_for(key)))
    try:
        z = model(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
    finally:
        for hook in hooks:
            hook.remove()
    return z, reads


def measure(model, rows, name):
    tok, _ = resources()
    result = []
    for j in range(0, len(rows), 8):
        block = rows[j : j + 8]
        seq = tensors([x["prefix"] for x in block], model.device)
        assert len({x["next"] for x in block}) == 1
        z, a = cut(model, seq)
        trials = {"same": z}
        if name in ("timing", "mi"):
            for xor, role in ((1, "tag"), (2, "relation")):
                for which in (("gate",), ("up",), ("gate", "up")):
                    q, pre = cut(model, seq, a, xor, which)
                    assert all(torch.equal(pre[k], a[k]) for k in a)
                    trials[role + "_" + "_".join(which)] = q
            verify, _ = cut(model, seq, a, 0, ("gate", "up"))
            assert torch.equal(verify, z)
        tag_blocks = {}
        if name != "primary":
            # Adversarial hybrids are only used to distinguish the final ID
            # from all earlier tag evidence. Neither is a well-formed copy.
            for key in ("close", "earlier"):
                ids = seq["input_ids"]
                twin = ids[torch.arange(len(ids), device=ids.device) ^ 1]
                hybrid = ids.clone()
                if key == "close":
                    hybrid[:, -1] = twin[:, -1]
                else:
                    hybrid[:, :-1] = twin[:, :-1]
                q, pre = cut(model, dict(seq, input_ids=hybrid))
                trials[key] = q
                tag_blocks[key] = pre
        for i, x in enumerate(block):
            values = dict(
                uid=x["uid"],
                group=x["group"],
                gate=float(a["gate"][i]),
                up=float(a["up"][i]),
                arms={},
            )
            for key, logits in trials.items():
                v = logits[i].float()
                top = int(v.argmax())
                values["arms"][key] = dict(
                    top=top,
                    stop=top == tok.eos_token_id,
                    copy=top == x["next"],
                    gap=float(v[tok.eos_token_id] - v[x["next"]]),
                )
            values["hybrids"] = {
                k: {axis: float(v[i]) for axis, v in q.items()}
                for k, q in tag_blocks.items()
            }
            result.append(values)
    return result


@torch.inference_mode()
def experiment(names, data, rows):
    from .freeze import verify
    from .confirm_run import PRIOR_MODEL, old_files

    verify()
    ref = json.loads((RELEASE / "compiled.json").read_text())
    old_files()
    primary = fingerprint(model_at(PRIOR_MODEL)) if "primary" in names else None
    model = model_at(device="cuda")
    source = sha256(json.dumps(rows).encode()).hexdigest()
    base = fingerprint(model)
    assert base == ref["original"]
    for name in names:
        with choice(model, name):
            sha = fingerprint(model)
            if name in ("timing", "notiming", "mi"):
                assert sha == ref["variants"][name]["sha256"]
            if name == "primary":
                assert sha == primary and sha != base
            free = natural(model, data, rows, name, sha, source)
            fixed = measure(model, rows, name)
        assert fingerprint(model) == base
        path = OUT / f"literal-copy-{name}.json"
        result = dict(source=source, free=free, fixed=fixed)
        if path.exists():
            assert json.loads(path.read_text()) == result
        else:
            save(path, result)
        print(name, free["totals"]["all"], flush=True)
    verify()


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = ArgumentParser()
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--names", nargs="+", choices=LABELS, default=LABELS)
    a = ap.parse_args()
    data, rows = inputs()
    if a.check:
        print(len(data), sha256(json.dumps(rows).encode()).hexdigest())
    else:
        experiment(a.names, data, rows)
