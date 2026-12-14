"""Which weights and tokens carry a copied digit in an already-started call?

Use heads nominated on the first eight families. Confirm on the remaining
twelve and independently run the original checkpoint. Compare the whole
head, recovery by restoring it, a complete Q/K/V cross, and source-token
value or key swaps with the other sender slots clamped. Direct-read
projections use physical rows/columns. No intervention enters decoding.
"""

from contextlib import contextmanager
from argparse import ArgumentParser
import torch
from .common import OUT, RELEASE, model_at, digest
from .summary import get
from .repeat_binding import (
    SOURCES,
    CHECK,
    SEED,
    ARMS,
    Paths,
    fixtures,
    store,
    readings,
    toward,
    finalists,
    WIDTH,
    choice,
    fingerprint,
    verify,
    put,
)
from .branches import shapley
import numpy as np


def direction(m, k, h, tok):
    # Actual W_O columns for this head and digit rows of the tied lm_head.
    a, b = tok
    read = (
        m.lm_head.weight[b].float() - m.lm_head.weight[a].float()
    ) * m.model.norm.weight.float()
    write = (
        m.model.layers[k]
        .self_attn.o_proj.weight[:, h * WIDTH : (h + 1) * WIDTH]
        .float()
    )
    w = read @ write
    assert torch.isfinite(w).all() and w.norm() > 0
    return w / w.norm()


def partition(a, b, e):
    delta = b.float() - a.float()
    along = (delta @ e)[:, None] * e
    rest = delta - along
    assert torch.allclose(delta, along + rest, rtol=0, atol=1.0e-5)
    norm = delta.norm(dim=1)
    fraction = along.norm(dim=1) / norm.clamp_min(1.0e-15)
    return (a.float() + along).to(a), (a.float() + rest).to(a), fraction


@contextmanager
def restrict(bank, k, h, source, axis):
    # No other site's values may change. Conservation checked separately.
    ordinary = bank.writes[k]
    a = ordinary[:, -1, h * WIDTH : (h + 1) * WIDTH]
    b = a[bank.perms[source]]
    u, v, n = partition(a, b, direction(bank.m, k, h, bank.tok))
    change = {"direct": u, "others": v, "together": b, "same": a}[axis]

    def replacement(m, args):
        out = ordinary.clone()
        out[:, -1, h * WIDTH : (h + 1) * WIDTH] = change
        return (out,)

    with bank.layers[k].self_attn.o_proj.register_forward_pre_hook(replacement):
        yield n


def component(bank, k, h, source):
    from .suffix_screen import suffix

    natural = bank.observed
    effect = {}
    branch = bank.swap(k, [h], source)
    effect["move"] = readings(branch, bank.tok)
    assert torch.equal(branch, bank.swap(k, [h], source, "qkv.all"))
    effect["layer"] = readings(bank.swap(k, None, source), bank.tok)
    effect["rescue"] = readings(bank.swap(k, [h], source, rescue=True), bank.tok)
    # Qwen3-1.7B shares each KV block between two successive query heads.
    effect["sibling"] = readings(bank.swap(k, [h ^ 1], source), bank.tok)
    for part in ["direct", "others", "together", "same"]:
        with restrict(bank, k, h, source, part) as fraction:
            z = suffix(bank.m, k, bank.cache)
        if part == "together":
            assert torch.equal(z, branch)
        if part == "same":
            assert torch.equal(z, bank.z)
        if part in ("direct", "others"):
            effect[part] = readings(z, bank.tok)
    values = [natural[:, 0]]
    for mask in range(1, 8):
        label = "".join(x for i, x in enumerate("qkv") if mask & (1 << i))
        key = label + ".all"
        q = (
            readings(bank.swap(k, [h], source, key), bank.tok)
            if mask < 7
            else effect["move"]
        )
        effect[key] = q
        values.append(q[:, 0])
    for subset in ("source", "except"):
        for t in ("k", "v", "kv"):
            key = t + "." + subset
            effect[key] = readings(bank.swap(k, [h], source, key), bank.tok)
    phi = shapley(torch.stack(values).double().cpu().numpy(), 3)
    return dict(
        layer=k,
        head=h,
        kv=h // 2,
        fraction=fraction.tolist(),
        attribution=phi.tolist(),
        interventions={k: v.tolist() for k, v in effect.items()},
    )


def assign(bank, source, noms):
    z = noms[source]
    i, j = z["nominated"][0]
    sites = {tuple(x) for x in (z["nominated"] + [z["projection"]])}
    extra = {}
    for k, h in sorted(sites - {(i, j)}):
        extra[f"{k}.{h}"] = readings(bank.swap(k, [h], source), bank.tok).tolist()
    return dict(major=component(bank, i, j, source), secondary=extra)


def stats(items, source):
    bit = SOURCES[source]

    def agreement(r):
        return [int(row[1]) for row in r]

    def metric(y, orig):
        vals = torch.tensor(y)[:, 0]
        return float(toward(vals, torch.tensor(orig)[:, 0], bit))

    contributions = []
    choices = []
    assumed = np.array([1 if not i & bit else -1 for i in range(4)])
    for t in items:
        a = t["observed"]
        b = t[source]["major"]
        h = b["interventions"]
        effects = {k: metric(v, a) for k, v in h.items()}
        effects["total"] = metric([a[i ^ bit] for i in range(4)], a)
        effects["fraction"] = float(np.mean(b["fraction"]))
        effects["relative_rescue"] = effects["layer"] - effects["rescue"]
        direct = t["projected"][source]
        effects["projection"] = direct
        for i, key in enumerate("qkv"):
            effects[key + "_phi"] = float(
                np.mean(np.asarray(b["attribution"][i]) * assumed)
            )
        assert abs(sum(effects[k + "_phi"] for k in "qkv") - effects["move"]) < 1.0e-4
        contributions.append(effects)
        obs = np.array(agreement(a))
        donor = obs[np.arange(4) ^ bit]
        moved = np.array(agreement(h["move"]))
        choices.append(
            dict(
                total=len(a),
                different=int((obs != donor).sum()),
                flipped=int((obs != moved).sum()),
                exact=int(((obs != donor) & (donor == moved)).sum()),
            )
        )
    keys = contributions[0]
    return dict(
        detail=contributions,
        mean={k: float(np.mean([r[k] for r in contributions])) for k in keys},
        effects_positive={k: sum(r[k] > 0 for r in contributions) for k in keys},
        choices={k: sum(a[k] for a in choices) for k in choices[0]},
    )


def counts(items):
    by_offer = {
        k: 0
        for k in [
            "n",
            "history",
            "user",
            "conflict",
            "aligned",
            "agree_both",
            "unrelated",
            "matched_natural",
            "reached",
        ]
    }
    for r in items:
        for i, p in enumerate(r["observed"]):
            y = int(p[1])
            a, b = r["tokens"]
            by_offer["n"] += 1
            if i in (1, 2):
                by_offer["conflict"] += 1
                by_offer["user"] += y == (b if i & 2 else a)
                by_offer["history"] += y == (b if i & 1 else a)
                by_offer["unrelated"] += y not in (a, b)
            else:
                by_offer["aligned"] += 1
                by_offer["agree_both"] += y == (b if i else a)
            if not i and r["natural_digit"] is not None:
                by_offer["reached"] += 1
                by_offer["matched_natural"] += y == r["natural_digit"]
    return by_offer


@torch.inference_mode()
def run():
    verify()
    data = fixtures()
    path = OUT / "repeat-nominate.json"
    trial = get(path)
    ids = store(data)
    assert trial["source"] == ids and trial["indices"] == SEED
    nominees = finalists(trial["changes"], trial["nominations"], trial["sites"])
    assert nominees == trial["winners"]
    m = model_at(device="cuda")
    reg = get(RELEASE / "compiled.json")
    result = {}
    for name in ARMS:
        with choice(m, name):
            tag = fingerprint(m)
            assert tag == (
                reg["original"] if name == "base" else reg["variants"]["mi"]["sha256"]
            )
            rows = []
            for j in CHECK:
                info = data[j]
                bank = Paths(m, info)
                d = bank.contributions()
                entry = dict(
                    uid=info["uid"],
                    tokens=info["tokens"],
                    natural_digit=info["natural_digit"],
                    observed=bank.observed.tolist(),
                    projected={},
                )
                for source, bit in SOURCES.items():
                    k, h = nominees[source]["nominated"][0]
                    w = d[:, k, h]
                    entry["projected"][source] = float(
                        toward(w[bank.perms[source]], w, bit)
                    )
                    entry[source] = assign(bank, source, nominees)
                rows.append(entry)
                print(name, j + 1, flush=True)
                del bank
            measures = {q: stats(rows, q) for q in SOURCES}
            result[name] = dict(
                model=tag, items=rows, outcomes=counts(rows), effects=measures
            )
            print(name, result[name]["outcomes"], flush=True)
        assert fingerprint(m) == reg["original"]
    put(
        OUT / "repeat-channels.json",
        dict(
            nomination=digest(path),
            source=ids,
            indices=CHECK,
            winners=nominees,
            models=result,
        ),
    )
    verify()


if __name__ == "__main__":
    p = ArgumentParser()
    args = p.parse_args()
    assert __debug__
    run()
