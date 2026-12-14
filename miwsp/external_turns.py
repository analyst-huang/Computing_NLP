"""Identify the point of regression or recovery on external development requests.

Use the original four-example groups in their original order to recover
exact returned token IDs. Compare regenerated records against the original
archived responses. Enumerate subsets of physically modified tensors, at
the first disagreement, and require both trajectories to agree with the
replay before using that disagreement for attribution.
"""

import json, hashlib
from .common import WORK, OUT, model_at, torch, save, digest
from .emitted import Returned, verify
from .branches import Program, diverge, inspect, analyze
from .summary import rows, validate, get
from .scope_cursor import TAG
from .stimuli import resources
from .free import cases, generate, probe_path, fingerprint
from .weights import read

P = "xdev"


def groups():
    g = {
        "condition": [],
        "transmit": [],
        "timing": [],
        "eligibility": [],
        "field": [],
        "name": [],
        "stop": [],
        "advance": [],
        "empty": [],
    }
    for o in read(WORK / "plans" / TAG):
        if o.layer == 17:
            k = "transmit" if o.op == "v" else "condition"
        elif o.layer in (16, 19):
            k = "eligibility"
        elif o.layer == 21:
            k = "name"
        else:
            assert o.layer == 27
            k = next(
                v
                for p, v in dict(
                    round6="timing",
                    argx="field",
                    goalstop="stop",
                    next="advance",
                    blank="empty",
                ).items()
                if o.label.startswith(p)
            )
        g[k].append(o)
    assert list(map(len, g.values())) == [24, 1, 3, 12, 3, 4, 6, 6, 6]
    return g


def rerun(m, p, name, indices, all_cases):
    path = WORK / "recovery-xdev" / (name + ".jsonl")
    old = list(map(json.loads, probe_path(name, P, "cuda").read_text().splitlines()))
    idx = sorted({j for i in indices for j in range(i - i % 4, i - i % 4 + 4)})
    assert all(j % 4 == i % 4 for i, j in enumerate(idx))
    part = [all_cases[i] for i in idx]
    data = [old[i] for i in idx]
    t, _ = resources()
    label = "recovery"
    with p.changed(0 if name == "base" else p.all):
        assert (
            fingerprint(m)
            == get(OUT / f"free-cuda-{name}--{P}.json")["info"]["weights"]
        )
        current = Returned(m, label, path, part, name)
        full = generate(current, t, part, path, batch_size=4)
    assert full == data
    ids = verify("cuda", name, label, full)
    print(name, len(full), "unchanged", flush=True)
    return dict(zip(idx, ids)), dict(
        requests=len(idx),
        replies=digest(path),
        token_ids=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
    )


@torch.inference_mode()
def run(m):
    o = fingerprint(m)
    p = Program(m, groups())
    tk, h = resources()
    a, b = [rows(k, P, "cuda") for k in ("base", TAG)]
    items = cases(P)
    changed = []
    for i, (u, v) in enumerate(zip(a, b, strict=True)):
        validate(u, v)
        if u.ok != v.ok:
            changed.append(i)
    assert len(changed) == 13 and len(items) == 576
    x, first = rerun(m, p, "base", changed, items)
    y, second = rerun(m, p, TAG, changed, items)
    requests = []
    for j in changed:
        c = items[j]
        i, v, w = diverge(x[j], y[j])
        initial = tk.encode(c.prompt(h), add_special_tokens=False)
        assert x[j][:i] == y[j][:i]
        q = dict(
            before=a[j].state,
            after=b[j].state,
            win=b[j].ok,
            uid=c.uid,
            group=c.group,
            family=c.family,
            step=i,
            old=v,
            updated=w,
            prompt=len(initial),
            prev=x[j][i - 2 : i] if i else [],
            required=len(c.calls),
        )
        requests.append((initial + x[j][:i], q))
    requests.sort(key=lambda row: len(row[0]))
    r = [q for _, q in requests]
    data = inspect(p, requests, step=4)
    assert fingerprint(m) == o
    out = analyze(p.tags, r, data)
    print("Replay", out["all"]["matched"], "of", len(r), flush=True)
    save(
        OUT / "external-turns-cuda.json",
        dict(
            panel=P,
            tag=TAG,
            base=first,
            modified=second,
            origin=o,
            tags=p.tags,
            items=r,
            summary=out,
            scores={k: v.tolist() for k, v in data.items()},
        ),
    )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    run(model_at(device="cuda"))
