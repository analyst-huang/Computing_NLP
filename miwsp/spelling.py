"""Post-lock lexical control. Only local no-tools prompts.

Two birds have names in two tokens with ordinary BPE, starting in sp and
st respectively. Two controls have one-token names. In all copying and
editing tasks we can check the complete text. The open prompts have no
assigned correct answer. No test, prompt or threshold modifies weights.
"""

from argparse import ArgumentParser
from collections import defaultdict, Counter
from hashlib import sha256
import json
from wsp.probe import Case
from wsp.generate import generate
from wsp.synthetic import msg
from .common import (
    OUT,
    WORK,
    RELEASE,
    digest,
    resources,
    save,
    model_at,
    torch,
    tensors,
)
from .intrusion import SCENES, HELD, BASELINE, CELLS
from .emitted import Returned, verify as ids_for
from .free import choice, fingerprint
from .freeze import verify

PANEL = "bird_names"
BIRDS = {
    "sparrow": [978, 6044],
    "stork": [357, 669],
    "robin": [98585],
    "pigeon": [92544],
}
ALL = ["base", "mi", "noadvance"]


def tasks():
    tk, fmt = resources()
    cases, answers = [], []
    for j in HELD:
        place, x = SCENES[j]
        for k in ("copy", "lower"):
            for bird, pieces in BIRDS.items():
                assert tk.encode(" " + bird, add_special_tokens=False) == pieces
                full = x + " " + bird + "."
                if k == "copy":
                    prompt = (
                        "Repeat the following sentence exactly, with no other text.\n\n"
                        + full
                    )
                else:
                    prompt = (
                        "Change the bracketed bird name to lowercase and remove the brackets. "
                        "Keep everything else as it is. Return only the complete sentence.\n\n"
                        + x
                        + " ["
                        + bird.upper()
                        + "]."
                    )
                group = k + "_" + bird
                c = Case(f"birds_{j}_{group}", group, [msg(prompt)], [], [], place)
                cases.append(c)
                prefix = tk.encode(c.prompt(fmt), add_special_tokens=False)
                target = tk.encode(full, add_special_tokens=False)
                assert (
                    tk.encode(c.prompt(fmt) + full, add_special_tokens=False)
                    == prefix + target
                )
                assert target[-len(pieces) - 1 : -1] == pieces and target[-1] == 13
                answers.append(
                    dict(
                        target=full,
                        ids=target,
                        pos=len(target) - len(pieces) - 1,
                        prompt=prefix,
                        bird=bird,
                        part=k,
                    )
                )
    for j, place in enumerate(
        [v[0] for v in SCENES] + [BASELINE[0], "a village", "a bookshop", "a rock pool"]
    ):
        prompt = f"Write an opening paragraph about {place}."
        c = Case(f"free_opening_{j}", "open", [msg(prompt)], [], [], place)
        cases.append(c)
        answers.append(
            dict(
                target=None,
                part="open",
                prompt=tk.encode(c.prompt(fmt), add_special_tokens=False),
            )
        )
    assert (
        len(cases)
        == len({c.uid for c in cases})
        == len({tuple(r["prompt"]) for r in answers})
        == 156
    )
    return cases, answers


def first_diff(a, b):
    return next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))
    )


def indicators(x, a, c, record):
    d = dict(
        n=1,
        tokens=len(x),
        truncated=int(record["truncated"]),
        observed_sp=int(978 in x),
        observed_st=int(357 in x),
        markers=int(any(t in (151657, 151658) for t in x)),
    )
    if a["target"] is None:
        return d
    j = a["pos"]
    i = first_diff(x, a["ids"])
    d.update(
        exact=int(record["response"] == a["target"]),
        reached=int(i >= j),
        entered_word=int(i > j),
    )
    if len(BIRDS[a["bird"]]) == 2:
        d.update(second_exact=int(i >= j + 2), break_inside=int(i == j + 1))
    return d


def fixed(m, answers):
    focus = [a for a in answers if a.get("bird") in ("sparrow", "stork")]
    result = []
    b = m.model.layers[27].mlp
    for start in range(0, len(focus), 8):
        data = focus[start : start + 8]
        seq = tensors([a["prompt"] + a["ids"][: a["pos"] + 1] for a in data], m.device)
        trace = {}

        def product(module, args):
            trace["z"] = args[0][:, -1, CELLS].float()

        with b.down_proj.register_forward_pre_hook(product):
            z = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0].float()
        for i, a in enumerate(data):
            q = z[i]
            token = a["ids"][a["pos"] + 1]
            gap = q[token] - torch.maximum(q[:token].max(), q[token + 1 :].max())
            result.append(
                dict(
                    part=a["part"],
                    word=a["bird"],
                    chosen=int(q.argmax()),
                    target=token,
                    margin=float(gap),
                    z=trace["z"][i].tolist(),
                    word_gap=float(q[484] - q[6044]),
                )
            )
    return result


def collect(m, name, source, sha, cases, answers):
    tk, _ = resources()
    path = WORK / PANEL / (name + ".jsonl")
    meta = dict(source=source, model=sha)
    config = path.with_suffix(".source.json")
    if config.exists():
        assert meta == json.loads(config.read_text())
    else:
        assert not path.exists()
        save(config, meta)
    obs = Returned(m, PANEL, path, cases, name)
    raw = generate(obs, tk, cases, path, batch_size=4)
    groups = defaultdict(Counter)
    ids = ids_for("cuda", name, PANEL, raw)
    items = {}
    for c, a, x, r in zip(cases, answers, ids, raw, strict=True):
        out = indicators(x, a, c, r)
        for label in {c.group, a["part"], a.get("bird", "open")}:
            groups[label].update(out)
        items[c.uid] = out
    return (
        dict(
            model=sha,
            raw=digest(path),
            tokens=sha256(json.dumps(ids).encode()).hexdigest(),
            groups=dict(groups),
            items=items,
            fixed=fixed(m, answers),
        ),
        ids,
    )


@torch.inference_mode()
def experiment(cases, answers):
    verify()
    source = sha256(json.dumps(answers).encode()).hexdigest()
    m = model_at(device="cuda")
    meta = json.loads((RELEASE / "compiled.json").read_text())
    result = dict(source=source, models={}, paired={})
    corpus = {}
    for name in ALL:
        with choice(m, name):
            sha = fingerprint(m)
            assert sha == (
                meta["original"] if name == "base" else meta["variants"][name]["sha256"]
            )
            t, corpus[name] = collect(m, name, source, sha, cases, answers)
            result["models"][name] = t
            print(name, t["groups"]["sparrow"], t["groups"]["open"], flush=True)
        assert fingerprint(m) == meta["original"]
    for before, after in (("base", "mi"), ("noadvance", "mi")):
        table = defaultdict(Counter)
        for c, a, x, y in zip(
            cases, answers, corpus[before], corpus[after], strict=True
        ):
            first = first_diff(x, y)
            data = dict(n=1, changed=int(x != y))
            if x != y:
                data.update(
                    after_sp=int(first > 0 and x[first - 1] == 978),
                    after_st=int(first > 0 and x[first - 1] == 357),
                )
            if a["target"] is not None:
                left, right = [
                    result["models"][k]["items"][c.uid]["exact"]
                    for k in (before, after)
                ]
                data.update(gain=int(left < right), loss=int(left > right))
            for label in {c.group, a["part"], a.get("bird", "open")}:
                table[label].update(data)
        result["paired"][before + "_" + after] = dict(table)
    save(OUT / "spelling-cuda.json", result)
    verify()


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    c, d = tasks()
    if args.check:
        print(len(c), sha256(json.dumps(d).encode()).hexdigest())
    else:
        experiment(c, d)
