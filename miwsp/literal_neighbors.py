"""Disentangle the service, literal pair and wire-format contribution to mean offsets.

All variants replace components of each construction service, without
querying other splits. Keep the two orderings and sixteen assignments.
There is deliberately no label or response field in the activation cache.
"""

from argparse import ArgumentParser
from dataclasses import replace
from copy import deepcopy
from time import perf_counter
import hashlib, json
from .common import WORK, OUT, model_at, tensors, torch, save
from .stimuli import SPLIT, service, resources
from .role import role, MOVES
from .free import fingerprint

ALTERNATE = [
    ("green", "yellow"),
    ("metal", "folk"),
    ("open", "closed"),
    ("tiny", "huge"),
    ("purple", "gray"),
    ("pdf", "html"),
    ("east", "west"),
    ("rough", "clear"),
    ("straight", "box"),
    ("modern", "classic"),
    ("office", "school"),
    ("German", "Spanish"),
]
TYPES = ("literal", "symbol", "wrapper")


def neighbor(i, kind):
    assert i in SPLIT["source"]
    s = service(i)
    if kind == "literal":
        return replace(s, values=ALTERNATE[i])
    if kind == "symbol":
        return replace(s, values=("X", "Y"))
    assert kind == "wrapper"
    # Alter the interface names and the entity IDs, not the two values
    # or the requested relation. Rotate the tools in the prompt.
    api = deepcopy(s)
    actions = [api.lookup, api.other, api.mark]
    api.ids = (f"M{31+i}", f"P{81+i}")
    for j, c in enumerate(actions):
        c["arguments"][s.key] = api.ids[int(j == 1)]
    names = dict(
        zip(
            (s.lookup["name"], s.mark["name"], s.update),
            ("inspect_" + s.obj, "star_" + s.obj, "revise_" + s.obj),
        )
    )
    for row in api.tools + actions:
        row["name"] = names[row["name"]]
    api.update = names[s.update]
    api.tools = api.tools[1:] + api.tools[:1]
    return api


def examples(kind):
    for c in role("source", provider=lambda i: neighbor(i, kind)):
        yield replace(c, uid=kind + "_" + c.uid)


def aligned(kind):
    tk, fmt = resources()
    data = list(examples(kind))
    ids = [tk.encode(c.prompt(fmt), add_special_tokens=False) for c in data]
    assert len(set(map(tuple, ids))) == len(ids) == 384
    m = {}
    for key, stride in MOVES.items():
        n = 0
        for j, t in enumerate(ids):
            p = ids[j ^ stride]
            diff = sum(a != b for a, b in zip(t, p))
            assert len(p) == len(t) and diff == 1, (key, j, len(t), len(p), diff)
            n += 1
        m[key] = n
    return ids, dict(
        n=len(ids),
        changed_token_checks=m,
        sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    )


def dest(k):
    return WORK / f"neutral-{k}.pt"


class Finished(Exception):
    pass


def states(m, z, full=False):
    b = m.model.layers[17].post_attention_layernorm
    seen = []

    def record(mod, args, y):
        seen.append(y[:, -1].cpu().clone())
        if not full:
            raise Finished

    h = b.register_forward_hook(record)
    try:
        try:
            m.model(**z, use_cache=False)
            assert full
        except Finished:
            assert not full
    finally:
        h.remove()
    assert len(seen) == 1
    return seen[0]


@torch.inference_mode()
def collect(m, kind, ids, meta):
    if dest(kind).exists():
        assert torch.load(dest(kind), weights_only=True)["meta"] == meta
        return
    t = perf_counter()
    blocks = []
    for j in range(0, len(ids), 16):
        z = tensors(ids[j : j + 16], m.device)
        assert z["attention_mask"].all()
        x = states(m, z)
        if not j:
            assert torch.equal(x, states(m, z, True))
        blocks.append(x)
        if j % 64 == 0:
            print(kind, j, round(perf_counter() - t, 1), flush=True)
    where = dest(kind)
    torch.save(dict(meta=meta, x=torch.cat(blocks)), where.with_suffix(".tmp"))
    where.with_suffix(".tmp").replace(where)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("kinds", nargs="+", choices=TYPES)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    info = {k: aligned(k) for k in a.kinds}
    for k, (ids, meta) in info.items():
        print(k, meta, flush=True)
    save(OUT / "neutral-inputs.json", {k: v[1] for k, v in info.items()})
    if not a.check:
        m = model_at()
        f = fingerprint(m)
        for key, pair in info.items():
            collect(m, key, *pair)
            assert f == fingerprint(m)
