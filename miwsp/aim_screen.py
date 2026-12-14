"""All-position, fixed-syntax screen for real query updates.

Every comparison uses the existing prompt and a common syntax suffix that
contains no information about the desired action. The exact name's first
piece is scored over the full vocabulary. Control panels include real
writes, two anonymous slots, and conditions with similar functions.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from .common import OUT, save, torch, tensors, model_at
from .free import cases, fingerprint
from .name_probe import START
from .stimuli import resources
from .physical import input_at
from .suffix_screen import Stored, suffix

PANELS = (
    "goal",
    "role",
    "cube",
    "conditional",
    "negate",
    "shift",
    "op_start",
    "op_next",
)


def examples(panel):
    tk, fmt = resources()
    rows = []
    for c in cases(panel):
        if not c.calls:
            continue
        assert len(c.calls) == 1
        start = c.prompt(fmt) + START
        y = tk.encode(start, add_special_tokens=False)
        token = {}
        for t in c.tools:
            name = t["name"]
            z = tk.encode(start + name, add_special_tokens=False)
            assert z[: len(y)] == y
            token[name] = z[len(y)]
        assert len(set(token.values())) == len(token)
        target = c.calls[0]["name"]
        write = next(
            (v for k, v in token.items() if k.startswith(("change_", "edit_", "set_"))),
            -1,
        )
        rows.append((c.uid, c.group, y, token[target], write))
    return rows


def metrics(logits, tokens):
    # Correct target against maximum competitor including non-name tokens.
    r = torch.arange(len(tokens), device=logits.device)
    top = logits.topk(2, -1).values
    w = logits[r, tokens]
    pred = logits.argmax(-1)
    rival = torch.where(pred == tokens, top[:, 1], top[:, 0])
    return torch.stack([pred.float(), w.float() - rival.float()], 1)


def brief(obs, actual, rows):
    groups = defaultdict(list)
    for j, (uid, g, x, y, w) in enumerate(rows):
        groups["all"].append(j)
        groups[g].append(j)
        if w >= 0:
            groups["true_update" if w == y else "passive"].append(j)
    result = {}
    for key, idx in groups.items():
        pred = obs[idx, 0].long()
        wanted = torch.tensor([rows[j][3] for j in idx])
        write = torch.tensor([rows[j][4] for j in idx])
        ref = actual[idx, 0].long()
        a = ref == wanted
        b = pred == wanted
        v = obs[idx, 1]
        result[key] = dict(
            n=len(v),
            ok=int(b.sum()),
            win=int((b & ~a).sum()),
            loss=int((~b & a).sum()),
            update=int((pred == write).sum()),
            changed=int((pred != ref).sum()),
            margin=float(v.mean()),
            shift=float((v - actual[idx, 1]).mean()),
            mae=float((v - actual[idx, 1]).abs().mean()),
        )
    return result


def check(m, panel, options):
    items = examples(panel)
    original_layers = {v.start for v in options.values()}
    assert len(original_layers) == 1
    i = next(iter(original_layers))
    b = m.model.layers[i]
    scores = defaultdict(list)
    start = perf_counter()
    for j in range(0, len(items), 8):
        part = items[j : j + 8]
        seq = tensors([c[2] for c in part], m.device)
        ids = torch.tensor([c[3] for c in part], device=m.device)
        ref, cache = input_at(m, seq, [b])
        assert torch.equal(suffix(m, i, cache), ref)
        scores["base"].append(metrics(ref, ids).cpu())
        for name, entry in options.items():
            with entry.active():
                y = suffix(m, i, cache)
                if not j:
                    assert torch.equal(
                        y, m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                    ), name
                scores[name].append(metrics(y, ids).cpu())
        if j % 128 == 0:
            print(panel, j, len(items), round(perf_counter() - start, 1), flush=True)
    obs = {k: torch.cat(v) for k, v in scores.items()}
    record = {k: brief(v, obs["base"], items) for k, v in obs.items()}
    print(
        panel,
        [(k, r["all"]["ok"], r["all"]["loss"]) for k, r in record.items()],
        flush=True,
    )
    return dict(
        n=len(items),
        identity_first_batch=True,
        all_reference_replays_verified=True,
        items=[[x, g, y, w] for x, g, _, y, w in items],
        arms={k: v.meta for k, v in options.items()},
        scores=record,
        actual={k: v.tolist() for k, v in obs.items()},
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+", choices=PANELS)
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scope", required=True)
    a = ap.parse_args()
    m = model_at(device=a.device)
    sha = fingerprint(m)
    options = {k: Stored(m, k) for k in a.names}
    table = {}
    for panel in a.panels:
        table[panel] = check(m, panel, options)
        assert fingerprint(m) == sha
        save(OUT / f"aim-{a.device}-{a.scope}.json", table)


if __name__ == "__main__":
    main()
