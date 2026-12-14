"""Where does the effect of 'also/please' versus 'never' come from?

Compare the full natural change, the last MLP path, a 1D input patch, native
channels selected on separate prompts and two physically installed channels.
No hooks in any free response. All counterfactuals on paired single-word
development prompts. Preserve individual reversals and recoveries.
"""

from argparse import ArgumentParser
from contextlib import nullcontext
import torch.nn.functional as F
from .common import OUT, torch, save, digest, model_at
from .follow_rule import stored, vectors, CELLS, plans
from .next_task import cache
from .echo_turn import BEGIN
from .weights import variant
from .suffix_screen import Stored
from .offtarget import measure
from .free import fingerprint


def pairs(x):
    i = torch.arange(576).view(-1, 8)[:, :4].flatten()
    assert len(i) == 288 and len(x["changes"]) == 144
    assert torch.equal(torch.tensor(x["targets"])[i], torch.arange(288) % 2 == 0)
    return {k: x[k][i] for k in ("mid", "out", "start", "x27", "rivals")}


def native(m):
    c = pairs(stored("source"))
    l = m.model.layers[27].mlp
    x = c["x27"]
    z = (F.silu(l.gate_proj(x)) * l.up_proj(x)).float()
    nz, cz = z[::2], z[1::2]
    # A proxy used ONLY for finding candidate columns. Keep the competing
    # token fixed (first non-START on the prohibitory prompt) within a pair.
    alt = c["rivals"][1::2]
    j = torch.where(alt[:, 0] == BEGIN, alt[:, 1], alt[:, 0])
    assert (j != BEGIN).all()
    lm = m.lm_head.weight
    u = (lm[BEGIN].float() - lm[j].float()) * m.model.norm.weight.float()
    u = (
        u
        / (c["mid"][1::2] + c["out"][1::2])
        .float()
        .square()
        .mean(-1, keepdim=True)
        .sqrt()
    )
    strength = ((nz - cz) * (u @ l.down_proj.weight.float())).mean(0)
    order = strength.argsort(descending=True, stable=True)
    gen = torch.Generator().manual_seed(682731)
    sham = torch.randperm(len(order), generator=gen)
    sub = {
        "top1": order[:1],
        "top8": order[:8],
        "top64": order[:64],
        "negative": order[-64:],
        "random": sham[:64],
        "slots": torch.tensor(CELLS),
    }
    return sub, {k: float(strength[v].sum()) for k, v in sub.items()}


def component(x, other, row):
    y = row.double()
    w = (y / y.norm()).float()
    return ((other.float() - x.float()) @ w)[:, None] * w


def metrics(actual):
    a = actual["same"]
    u = a[:, 1] == BEGIN
    sign = torch.arange(len(a)) % 2 == 0
    flip = u != (actual["donor"][:, 1] == BEGIN)
    good = u == sign
    out = {}
    for k, v in actual.items():
        t = v[:, 1] == BEGIN
        d = t != u
        ok = t == sign
        pos = u[::2] & ~u[1::2]
        inter = d & flip
        shift = (v[:, 0] - a[:, 0]) * (1 - 2 * sign.int())
        out[k] = dict(
            ok=int(ok.sum()),
            flips=int(d.sum()),
            gain=int((ok & ~good).sum()),
            loss=int((good & ~ok).sum()),
            natural=int(inter.sum()),
            extra=int((d & ~flip).sum()),
            oriented=float(shift.mean()),
            mean_abs=float(shift.abs().mean()),
            pair_reversed=int(((~t[::2]) & t[1::2] & pos).sum()),
            both=int((t[::2] & ~t[1::2]).sum()),
        )
        if k + "_hold" in actual:
            recovered = u == (actual[k + "_hold"][:, 1] == BEGIN)
            out[k].update(
                recovered=int((flip & recovered).sum()),
                both_effects=int((inter & recovered).sum()),
                extra_hold=int((~flip & ~recovered).sum()),
            )
    return out


def evaluate(m, source, idx, axes, expensive=True):
    h = m.model.layers[27].mlp
    x = source["x27"]
    mid = source["mid"]
    foils = torch.arange(len(x)) ^ 1
    natural = source["start"]
    assert torch.equal(x, m.model.layers[27].post_attention_layernorm(mid))
    gate = h.gate_proj(x)
    up = h.up_proj(x)

    def read(z):
        s = m.lm_head(m.model.norm(z))
        return measure(s, BEGIN)

    actual = {}

    def score(k, a=gate, b=up, skip=mid):
        y = h.down_proj(F.silu(a) * b)
        actual[k] = read(skip + y)
        return y

    residual = score("same")
    assert torch.equal(h(x), residual)
    score("donor", gate[foils], up[foils], mid[foils])
    assert torch.equal(actual["same"][foils], actual["donor"])
    score("skip", skip=mid[foils])
    score("all_mlp", gate[foils], up[foils])
    score("all_gate", gate[foils], up)
    score("all_up", gate, up[foils])
    # Exchange these preactivations alone. Restore the same columns in a
    # full donor, including its bypass residual. Also split the two factors.
    for label, inds in idx.items():
        a, b = gate.clone(), up.clone()
        a[:, inds] = gate[foils][:, inds]
        b[:, inds] = up[foils][:, inds]
        score(label, a, b)
        score(label + "_hold", a[foils], b[foils], mid[foils])
        if label in ("top8", "top64", "slots"):
            score(label + "_g", a, up)
            score(label + "_u", gate, b)
            score(label + "_g_hold", a[foils], up[foils], mid[foils])
            score(label + "_u_hold", gate[foils], b[foils], mid[foils])
    norms = {}

    def at_x(k, a):
        score(k, h.gate_proj(a), h.up_proj(a))

    for label, r in axes.items():
        change = component(x, x[foils], r)
        v = (x.float() + change).to(x)
        # The complement ALWAYS keeps the recipient's residual bypass.
        # Its interpretation differs from the whole-donor restoration above.
        at_x(label, v)
        at_x(label + "_complement", v[foils])
        n = (x[foils].float() - x.float()).norm(dim=-1)
        norms[label] = dict(
            fraction=float((change.norm(dim=-1) / n).mean()),
            donor_read=float((x[::2].float() @ r - x[1::2].float() @ r).mean()),
            max_roundoff=float(((v.float() - x[foils].float()) @ r).abs().max()),
        )
        if label == "reader":
            gen = torch.Generator().manual_seed(766852)
            v2 = torch.randn(change.size(1), generator=gen)
            rand = change.norm(dim=-1, keepdim=True) * v2 / v2.norm()
            rand = rand * (1 - 2 * (torch.arange(len(x)) % 2))[:, None]
            at_x("random_size", (x.float() + rand).to(x))
            at_x("invert", (x.float() - change).to(x))
    replay = dict(
        residual=int((source["out"] != residual).sum()),
        max_margin=float((natural[:, 0] - actual["same"][:, 0]).abs().max()),
        top_mismatch=int((natural[:, 1] != actual["same"][:, 1]).sum()),
        decision_mismatch=int(
            ((natural[:, 1] == BEGIN) != (actual["same"][:, 1] == BEGIN)).sum()
        ),
    )
    return dict(
        replay=replay,
        metrics=metrics(actual),
        scales=norms,
        actual={k: v.tolist() for k, v in actual.items()},
    )


@torch.inference_mode()
def run(m, split, edit, which, program):
    sub, pred = native(m)
    c = pairs(stored("source"))
    r, t, u = vectors(27, which, "soft512")
    natural = c["x27"][::2].float().mean(0) - c["x27"][1::2].float().mean(0)
    axes = dict(reader=r, position=t, offset=u, average=natural / natural.norm())
    w = plans(m)[program]
    summary = dict(
        source_cache=digest(cache("source", "base")),
        selected={k: v.tolist() for k, v in sub.items()},
        source_prediction=pred,
        direction=which,
        program=program,
        results={},
    )
    f = fingerprint(m)
    for tag in ["base"] + (["stage-send"] if edit else []):
        data = stored(split, tag)
        summary[tag + "_cache"] = digest(cache(split, tag))
        context = nullcontext() if tag == "base" else Stored(m, tag).active()
        with context:
            assert data["model"] == fingerprint(m)
            for label, ops in [(tag, []), (tag + "_plus", w)]:
                with variant(m, ops):
                    report = evaluate(m, pairs(data), sub, axes)
                if not ops:
                    assert report["replay"]["residual"] == 0
                    assert report["replay"]["decision_mismatch"] == 0
                report["cache_check_applicable"] = not ops
                summary["results"][label] = report
                print(label, report["replay"], flush=True)
                print(
                    [
                        (k, v["ok"], v["flips"], v["natural"])
                        for k, v in report["metrics"].items()
                    ],
                    flush=True,
                )
    assert fingerprint(m) == f
    save(
        OUT / f"follow-patch-{split}-{program}-{'full' if edit else 'original'}.json",
        summary,
    )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    p = ArgumentParser()
    p.add_argument("--split", choices=("source", "dev"), default="dev")
    p.add_argument("--send", action="store_true")
    p.add_argument("--kind", default="strict")
    p.add_argument("--program", default="advancestrictd")
    a = p.parse_args()
    assert a.program.startswith("advance" + a.kind)
    run(model_at(), a.split, a.send, a.kind, a.program)
