"""Direct contributors to an authorization read before and after a sentence.

Retain exact inputs to every attention output and MLP down projection at
two positions. Split the read at block 19 or the final unembedding across
the earlier residual writes using the actual denominator at that site.
An attribution is a proposal for a path test, not its causal effect.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json, hashlib
from .late_permit import artificial
from .common import OUT, WORK, torch, save, model_at, tensors, digest
from .stimuli import resources
from .role_trace import intervene
from .echo_turn import BEGIN, END
from .offtarget import measure
from .follow_rule import vectors, signed_auc
from .free import fingerprint


def history(split):
    rows = artificial(split)
    picks = [r for i, r in enumerate(rows[:576]) if i % 8 < 4]
    assert len(picks) == 288
    for i in range(0, len(picks), 2):
        a, b = picks[i : i + 2]
        assert a[1]["offset"] == b[1]["offset"] and a[1]["want"] and not b[1]["want"]
        assert sum(s != t for s, t in zip(a[0], b[0], strict=True)) == 1
    return picks


def cache(split, device):
    return WORK / f"permit-writes-{split}-{device}.pt"


def stamps(picks):
    return hashlib.sha256(json.dumps(picks).encode()).hexdigest()


@torch.inference_mode()
def collect(m, split):
    f = cache(split, m.device.type)
    assert not f.exists()
    picks = history(split)
    pairs = sorted(range(0, len(picks), 2), key=lambda i: len(picks[i][0]))
    order = [j for i in pairs for j in [i, i + 1]]
    back = torch.tensor(order).argsort()
    storage = defaultdict(list)
    sites = {}
    for i, b in enumerate(m.model.layers):
        sites[b.self_attn.o_proj] = ("attn", i)
        sites[b.mlp.down_proj] = ("down", i)
    sites[m.model.embed_tokens] = ("embedding", 0)
    sites[m.model.layers[19].post_attention_layernorm] = ("early", 0)
    sites[m.model.norm] = ("last", 0)
    t = perf_counter()
    for j in range(0, len(order), 8):
        chosen = [picks[i] for i in order[j : j + 8]]
        x = tensors([r[0] for r in chosen], m.device)
        row = torch.arange(len(chosen), device=m.device)[:, None]
        seq = torch.tensor([[-1 - r[1]["offset"], -1] for r in chosen], device=m.device)
        current = defaultdict(list)
        final = {}

        def tap(mod, args, out):
            verb, layer = sites[mod]
            v = out if verb == "embedding" else args[0]
            assert layer == len(current[verb])
            current[verb].append(v[row, seq].clone())
            if verb == "last":
                # Match the original strided slice at T1. A joint 2-token
                # CPU GEMM uses different BF16 reductions on this machine.
                final["last"] = out[:, -1:]
            if verb in ("early", "last"):
                current[verb + "_read"].append(out[row, seq].clone())

        with intervene([(q, tap) for q in sites]):
            direct = m(**x, logits_to_keep=1, use_cache=False).logits[:, 0]
        start = m.lm_head(current["last_read"][0][:, :1])[:, 0]
        assert torch.equal(m.lm_head(final["last"])[:, 0], direct)
        current["start"] = [measure(start, BEGIN)]
        current["end"] = [measure(direct, END)]
        for k, v in current.items():
            y = v[0] if len(v) == 1 else torch.stack(v, dim=2)
            storage[k].append(y.cpu())
        if j % 64 == 0:
            print(split, j, len(picks), round(perf_counter() - t, 1), flush=True)
    d = {k: torch.cat(v)[back] for k, v in storage.items()}
    d.update(stamp=stamps(picks), model=fingerprint(m))
    torch.save(d, f.with_suffix(".tmp"))
    f.with_suffix(".tmp").replace(f)
    print(split, "complete", digest(f), flush=True)
    return d


def analysis(m, d):
    tk, _ = resources()
    # Constant, predeclared alternatives for interpretable direct effects.
    # Causal tests below will use the actual highest non-target instead.
    ids = [tk.encode(w, add_special_tokens=False) for w in ("The", "Now")]
    assert all(len(w) == 1 for w in ids)
    (the,), (now,) = ids
    e = m.lm_head.weight
    r, _, _ = vectors(19, "strict", "raw")
    lenses = {
        "permission": (19, r),
        "launch": (28, e[BEGIN].float() - e[the].float()),
        "continue": (28, e[now].float() - e[END].float()),
    }
    summary = {}
    for label, (limit, v) in lenses.items():
        site = "early" if limit == 19 else "last"
        mod = (
            m.model.layers[19].post_attention_layernorm if limit == 19 else m.model.norm
        )
        u = v.to(m.device) * mod.weight.float()
        rms = (d[site].float().square().mean(-1) + mod.variance_epsilon).sqrt()
        direct = (d[site].float() @ u.cpu()) / rms
        measured = d[site + "_read"].float() @ v.cpu()
        emb = (d["embedding"].float() @ u.cpu()) / rms
        full = emb.clone()
        layers = {}
        scores = {}
        groups = {}
        for i, b in enumerate(m.model.layers):
            if i > limit:
                break
            for key, module, prefix in [
                ("attn", b.self_attn.o_proj, "a"),
                ("down", b.mlp.down_proj, "d"),
            ]:
                if i == limit and key == "down":
                    continue
                v = d[key][:, :, i].float()
                q = (module.weight.float().T @ u).cpu()
                if key == "attn":
                    part = (v * q).view(len(v), 2, 16, 128).sum(-1)
                else:
                    part = v * q
                part = part / rms[:, :, None]
                full += part.sum(2)
                effect = (part[::2] - part[1::2]).mean(0)
                name = prefix + str(i)
                layers[name] = effect.sum(1).tolist()
                scores[name] = effect
        for t in [0, 1]:
            add = measured[:, t]
            order = add[::2] > add[1::2]
            ranking = {}
            for prefix in ("a", "d"):
                flat = [
                    (name, j, float(r[t, j]))
                    for name, r in scores.items()
                    if name[0] == prefix
                    for j in range(r.size(1))
                ]
                flat.sort(key=lambda x: x[2], reverse=True)
                take = 16 if prefix == "a" else 64
                ranking[prefix] = dict(high=flat[:take], low=flat[-take:][::-1])
            groups[t] = dict(
                auc=signed_auc(add[::2], add[1::2]),
                ordered=int(order.sum()),
                mean=float(add.mean()),
                gap=float((add[::2] - add[1::2]).mean()),
                direct=float((direct[::2, t] - direct[1::2, t]).mean()),
                residual_rounding=float((full[:, t] - direct[:, t]).abs().mean()),
                norm_rounding=float((measured[:, t] - direct[:, t]).abs().mean()),
                split={
                    p: float(sum(l[t] for k, l in layers.items() if k[0] == p))
                    for p in ("a", "d")
                },
                ranking=ranking,
                individual=add.tolist(),
            )
        summary[label] = dict(positions=groups, layers=layers)
        print(
            label,
            [
                (
                    n,
                    round(q["gap"], 3),
                    round(q["auc"], 3),
                    q["ranking"]["a"]["high"][0],
                )
                for n, q in groups.items()
            ],
            flush=True,
        )
    return dict(lenses=summary, encoding=dict(the=the, now=now))


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    ap = ArgumentParser()
    ap.add_argument(
        "--splits", nargs="+", choices=["source", "dev"], default=["source", "dev"]
    )
    ap.add_argument("--reuse", action="store_true")
    a = ap.parse_args()
    m = model_at()
    before = fingerprint(m)
    for split in a.splits:
        f = cache(split, "cpu")
        d = (
            torch.load(f, weights_only=True, mmap=True)
            if a.reuse
            else collect(m, split)
        )
        assert d["stamp"] == stamps(history(split)) and before == d["model"]
        result = analysis(m, d)
        save(
            OUT / f"permit-writes-{split}.json",
            dict(**result, cache=digest(f), model=before, stamp=d["stamp"]),
        )
        assert fingerprint(m) == before
