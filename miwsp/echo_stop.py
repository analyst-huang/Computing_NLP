"""A delayed-stop intervention at the end of a sentence, and its controls.

Read the initial comparison's transmitted component. Use a background
covector as an offset and a scope covector for position. Only an existing
SwiGLU cell and the ordinary final-layer normalization deliver the write.
"""

from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
import torch.nn.functional as F
from .common import model_at, OUT, save, torch
from .echo_real import cache
from .echo_read import L, reads, data, samples
from .echo_turn import END
from .round8 import set_cell
from .offtarget import measure, layer_after

CELL = 642


def axis(m):
    d = m.lm_head.weight[END].float() * m.model.norm.weight.float()
    return d


def recipes():
    for key in ("swap", "shield", "center", "null", "observed", "before"):
        for name, sig, thresh, gain in [
            ("base", 1, 0.35, 36),
            ("s", 1, 0.65, 36),
            ("h", 1, 0.35, 64),
            ("wide", 1, 0.15, 36),
            ("tight", 0.5, 0.18, 36),
            ("narrow", 0.5, 0.30, 56),
        ]:
            yield "echo" + key + name, key, sig, thresh, gain
    for key, sig, thresh in [("reversed", -1, 0.35), ("position", 0, -0.5)]:
        yield "echo" + key, "swap", sig, thresh, 36


@lru_cache(maxsize=1)
@torch.inference_mode()
def plans(m):
    v = axis(m)
    out = {}
    for label, kind, sig, thresh, gain in recipes():
        r, t, u, rms = reads(kind=kind)
        # At r=1, t=1 and u=1 this targets the desired increase in
        # the end logit at a fixed reference denominator. A rescaled
        # direction leaves actual RMSNorm untouched.
        gate = 6 * (sig * r + 2 * t - (2 + thresh) * u)
        ref = F.silu(torch.tensor(6 * (abs(sig) - thresh)))
        d = v * (gain * rms / (v @ v)) / ref
        power = 2 ** round(0.5 * float(torch.log2(d.norm() / t.norm())))
        out[label] = set_cell(m, L, CELL, gate, t * power, d / power, label)
    return out


def matrices(m):
    names = []
    full = []
    b = m.model.layers[L].mlp
    for label, ops in plans(m).items():
        w = [
            b.gate_proj.weight[CELL],
            b.up_proj.weight[CELL],
            b.down_proj.weight[:, CELL],
        ]
        for j, op in enumerate(ops):
            assert op.op == ("gate", "up", "down")[j]
            delta = op.write if j == 2 else op.read
            w[j] = (w[j].float() + delta).bfloat16()
        full.append(torch.stack(w))
        names.append(label)
    return names, torch.stack(full)


def estimates(m, panels, simulated):
    names, w = matrices(m)
    read, up, down = w.unbind(1)
    _, _, _, rms = reads()
    scale = down.float() @ axis(m) / rms
    result = {k: {} for k in names}

    def add(key, x, labels=None, score=None, details=False):
        z = (
            F.silu(F.linear(x.bfloat16(), read)) * F.linear(x.bfloat16(), up)
        ).float() * scale
        for k, y in zip(names, z.T):
            r = dict(
                n=len(y),
                rms=float(y.square().mean().sqrt()),
                max=float(y.max()),
                min=float(y.min()),
                count=int((y > 10).sum()),
            )
            if score is not None:
                assert len(score) == len(labels) == len(y)
                stop = y + score[:, 0] > 0
                for s in sorted(set(labels)):
                    idx = torch.tensor([e == s for e in labels])
                    r[s] = dict(
                        n=int(idx.sum()),
                        stop=int(stop[idx].sum()),
                        mean=float(y[idx].mean()),
                    )
            if details:
                r["predicted"] = y.tolist()
            result[k][key] = r

    for key, v in samples(L, "ln2").items():
        add(key, v)
    for j in simulated:
        saved = data("dev", j)
        labels = ["needed", "stop"] * 192
        for name in ["all", "partner", "remove"]:
            add(
                f"dev{j}_" + name,
                saved[name + "_read"][:, 1],
                labels,
                saved[name + "_z"],
            )
        add(f"dev{j}_initial", saved["all_read"][:, 0])
    for panel in panels:
        state = torch.load(cache(panel, "cpu"), weights_only=True)
        labels = [
            "needed" if r["expected"] else "excess" if r["call"] else "quiet"
            for r in state["rows"]
        ]
        add(
            "real_" + panel,
            m.model.layers[L].post_attention_layernorm(state["mid"]),
            labels,
            state["score"],
            True,
        )
    return result


def exact(m, panels, names):
    out = {}
    for panel in panels:
        state = torch.load(cache(panel, "cpu"), weights_only=True)
        mid = state["mid"]
        stats = state["rows"]
        states = defaultdict(list)
        for x in mid.split(16):
            for name in ["base", *names]:
                ops = [] if name == "base" else plans(m)[name]
                t = layer_after(m.model.layers[L], x, ops)
                logits = m.lm_head(m.model.norm(t))
                states[name].append(measure(logits, END))
        obs = {k: torch.cat(v) for k, v in states.items()}
        ref = state["score"]
        replay = obs["base"]
        equal = (ref == replay).all(1)
        follows = ref[:, 1].eq(torch.tensor([r["nxt"] for r in stats]))
        result = {}
        for name, scores in obs.items():
            d = {}
            for j, r in enumerate(stats):
                group = (
                    "needed" if r["expected"] else "excess" if r["call"] else "quiet"
                )
                if group not in d:
                    d[group] = dict(n=0, stop=0, matched=0, matched_stop=0)
                z = d[group]
                z["n"] += 1
                e = int(scores[j, 1] == END)
                z["stop"] += e
                z["matched"] += int(follows[j] and equal[j])
                z["matched_stop"] += int(follows[j] and equal[j]) * e
            result[name] = d
        out[panel] = dict(
            n=len(stats),
            rows=stats,
            full_logit_measure_equal=int(equal.sum()),
            matches_text=int(follows.sum()),
            summary=result,
            scores={k: v.tolist() for k, v in obs.items()},
        )
        print(
            panel, len(stats), int(equal.sum()), int(follows.sum()), result, flush=True
        )
    return out


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--panels", nargs="*", default=[])
    ap.add_argument("--simulated", type=int, nargs="*", default=[])
    ap.add_argument("--exact", nargs="+")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    m = model_at()
    if a.exact:
        result = exact(m, a.panels, a.exact)
        kind = "exact"
    else:
        kind = "estimate"
        result = estimates(m, a.panels, a.simulated)
        for key, r in result.items():
            print(
                key,
                max(
                    round(r[k]["max"], 1)
                    for k in (
                        "plain_reply",
                        "tool_prompt",
                        "tool_reply",
                        "pre",
                        "call",
                        "end",
                    )
                ),
                [
                    [
                        t,
                        q.get("excess", {}).get("stop"),
                        q.get("needed", {}).get("stop"),
                    ]
                    for t, q in r.items()
                    if t.startswith("real_")
                ],
                flush=True,
            )
    save(OUT / f"echo-{kind}-{a.tag}.json", result)


if __name__ == "__main__":
    main()
