"""Check complete BF16 empty-object programs and off-target projections.

Membership and masks are used to count effects only. Each exact pass at
the final MLP uses all 151,936 logits including tokens outside the syntax
contrast. The estimated scan is cheaper and holds final RMS fixed.
"""

from argparse import ArgumentParser
from collections import defaultdict
import json
from .common import OUT, model_at, torch, save, digest
from .blank_gate import plans, observed, protected, compare, EMPTY, FULL
from .blank_path import axes
from .blank_actual import path as traces
from .follow_rule import stored
from .native import samples
from .weights import variant
from .offtarget import measure
from .free import fingerprint
import torch.nn.functional as F


def real(tag):
    f = traces(tag)
    record = json.loads((OUT / f"blank-actual-{tag}.json").read_text())
    assert digest(f) == record["cache_sha"]
    d = torch.load(f, weights_only=True)
    assert record["model"] == d["model"] and record["sha"] == d["sha"]
    return d


def groups(d):
    groups_ = {"all": torch.arange(len(d["mid"]))}
    actual = "metadata" in d
    if actual:
        sub = defaultdict(list)
        for j, (_, idx, label, t, req) in enumerate(d["metadata"]):
            same = int(d["decision"][j, 1]) == t
            for g in [label] + (
                ["mandatory" if req else "optional"] if t == FULL else []
            ):
                sub[g].append(j)
                if same:
                    sub[g + "_same"].append(j)
        groups_.update({k: torch.tensor(v) for k, v in sub.items()})
    else:
        for j, k in enumerate(
            ["empty", "filled", "required", "implicit", "stated", "question", "choice"]
        ):
            idx = torch.arange(240)
            mask = [
                d["empty"],
                ~d["empty"],
                idx % 10 >= 8,
                idx % 10 == 4,
                idx % 10 == 6,
                idx % 10 < 2,
                (idx % 10 == 2) | (idx % 10 == 3),
            ][j]
            groups_[k] = idx[mask]
    return groups_


def dev():
    d = observed("dev").copy()
    d["mid"] = d["mid27"]
    return d


def columns(m):
    out = []
    for k, ops in plans(m).items():

        def installed(j):
            item = ops[j]
            w = m.get_parameter(item.target)
            old = w[item.region].float().squeeze()
            val = item.write if item.op == "down" else item.read
            return (old + val * item.scale).bfloat16()

        g, u, v = (torch.stack([installed(j), installed(j + 3)]) for j in range(3))
        out.append((k, g, u, v))
    gg, uu, dd = (torch.cat([v[j] for v in out]) for j in (1, 2, 3))
    return [v[0] for v in out], gg, uu, dd.float() @ axes(m)


def panels(m, use):
    for tag in ["dev"] + use:
        x = dev() if tag == "dev" else real(tag)
        z = m.model.layers[27].post_attention_layernorm(x["mid"])
        for label, idx in groups(x).items():
            yield tag + "_" + label, z[idx]
    yield "construction_required", protected(27)[1]
    for k, x in samples(27, "ln2").items():
        yield "bg_" + k, x
    yield "t0", stored("dev")["x27"]


def screen(m, actual):
    keys, g, u, v = columns(m)
    r = observed("source")
    rms = (r["mid27"] + r["out"]).float().square().mean(1).sqrt().median()
    out = {}
    for label, x in panels(m, actual):
        y = x.bfloat16()
        w = F.silu(y @ g.T) * (y @ u.T)
        est = (w.float() * v / rms).reshape(len(x), len(keys), 2).sum(2)
        out[label] = dict(
            n=len(x),
            scores={
                k: dict(
                    average=float(z.mean()),
                    high=float(z.max()),
                    low=float(z.min()),
                    large=int((z.abs() > 5).sum()),
                    modest=int((z.abs() > 1).sum()),
                )
                for k, z in zip(keys, est.T)
            },
        )
    return out


def exact(m, keys, tag):
    from .suffix_screen import Stored
    from contextlib import nullcontext

    d = dev() if tag == "dev" else real(tag)
    choices = plans(m)
    first = tag in ("dev", "base")
    ctx = nullcontext() if first else Stored(m, tag).active()
    h = m.model.layers[27]
    ids = groups(d)
    score = {}
    measurements = {}
    with ctx:
        assert fingerprint(m) == (d["model"] if tag != "dev" else d["meta"]["model"])
        mid = d["mid"]
        old = h.post_attention_layernorm(mid)
        for key in ["same"] + keys:
            with variant(m, choices[key] if key != "same" else []):
                y = measure(m.lm_head(m.model.norm(mid + h.mlp(old))), EMPTY)
            if key == "same":
                baseline = y
                if tag == "dev":
                    assert torch.equal(d["decision"], y)
            measurements[key] = y.tolist()
            score[key] = {}
            for s, idx in ids.items():
                q = y[idx]
                r = baseline[idx]
                if tag == "dev":
                    score[key][s] = compare(d["empty"][idx], r, q)
                else:
                    a = q[:, 1] == EMPTY
                    b = r[:, 1] == EMPTY
                    score[key][s] = dict(
                        n=len(idx),
                        now=int(a.sum()),
                        old=int(b.sum()),
                        switch=int((a & ~b).sum()),
                        revert=int((~a & b).sum()),
                        other=int(((q[:, 1] != FULL) & ~a).sum()),
                        shift=float((q[:, 0] - r[:, 0]).mean()),
                    )
    return dict(
        n=len(baseline),
        same=int(baseline[:, 1].eq(d["decision"][:, 1]).sum()),
        max_diff=float((d["decision"][:, 0] - baseline[:, 0]).abs().max()),
        scores=score,
        measurements=measurements,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--actual", nargs="*", choices=["base", "stage-send"], default=[])
    ap.add_argument("--exact", nargs="+")
    ap.add_argument("--scope", default="first")
    a = ap.parse_args()
    assert not (OUT / "LOCK.json").exists()
    m = model_at()
    f = fingerprint(m)
    if a.exact:
        for name in ["dev"] + a.actual:
            result = exact(m, a.exact, name)
            save(OUT / f"blank-real-{name}-{a.scope}.json", result)
            print(name, result["n"], result["same"], result["max_diff"], flush=True)
            for k, v in result["scores"].items():
                print(k, v["all"], flush=True)
    else:
        result = screen(m, a.actual)
        save(OUT / f"blank-gate-{a.scope}.json", result)
    assert f == fingerprint(m)
