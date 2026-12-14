"""Recompute the final MLP at a natural sentence boundary with two edits.

Compare a real prefix with its one-word counterfactual. Preserve sentence,
position, competing outputs, and all remaining paths. Separate switching
the post-SwiGLU products, their inputs and individual terms in each gate.
This is a mediated effect at t1, prior to any free-run retracing.
"""

from argparse import ArgumentParser
from contextlib import nullcontext
import torch.nn.functional as F
from .common import OUT, torch, save, model_at
from .late_read import source, classes, ordered
from .echo_turn import END
from .veto_pair import plans, CELLS, denial
from .echo_read import reads
from .suffix_screen import Stored
from .weights import variant
from .offtarget import measure
from .free import fingerprint


def analyze(dataset, scores):
    sel, (pos, neg) = ordered(dataset["records"])
    swap = torch.arange(len(dataset["records"]))
    swap[pos] = neg
    swap[neg] = pos
    labels = classes(dataset)
    labels.update(positive=pos.tolist(), negative=neg.tolist())
    a = scores["base"]
    labs = dataset["records"]
    equal = dataset["end"][:, 1] == a[:, 1]
    if "nxt" in labs[0]:
        equal &= torch.tensor([t["nxt"] for t in labs]) == a[:, 1]
    old = a[:, 1] == END
    e = scores["active"][:, 1] == END
    for k, entries in list(labels.items()):
        if not k.endswith("_replayed"):
            labels[k + "_exact"] = [i for i in entries if equal[i]]
    summary = {}
    for name, z in scores.items():
        news = z[:, 1] == END
        over = {}
        for k, ix in labels.items():
            if not ix:
                continue
            a0 = old[ix]
            a1 = e[ix]
            c = news[ix]
            flipped = a0 != a1
            forced_end = ~a0 & c
            moved = c != a1
            over[k] = dict(
                n=len(ix),
                stop=int(c.sum()),
                extra=int(forced_end.sum()),
                removed=int((a0 & ~c).sum()),
                other=int(((z[ix, 1] != a[ix, 1]) & ~a0 & ~c).sum()),
                reversed=int((flipped & moved).sum()),
                off=int((~flipped & moved).sum()),
                margin=float(z[ix, 0].mean()),
                delta=float((z[ix, 0] - a[ix, 0]).mean()),
            )
        summary[name] = over
    return dict(
        replay=int(equal[sel].sum()),
        n=len(sel),
        ordered=int((a[neg, 0] > a[pos, 0]).sum()),
        paired=len(neg),
        groups=summary,
    )


@torch.inference_mode()
def test(m, label):
    d = source(label)
    x, mid = d["x27"], d["mid"]
    net = m.model.layers[-1].mlp
    positions, (pos, neg) = ordered(d["records"])
    swap = torch.arange(len(x))
    swap[pos] = neg
    swap[neg] = pos
    sel = CELLS
    tag = label.removeprefix("free-")
    if label.startswith("free-") and tag != "base":
        ctx = Stored(m, tag).active()
    else:
        ctx = nullcontext()
    control = plans(m)
    _, t, b, _ = reads(kind="null")
    terms = dict(
        instruction=60 * (x.float() @ denial("guarded")),
        period=60 * (x.float() @ t),
        offset=-78 * (x.float() @ b),
    )
    scores = {}

    def evaluate(k, z):
        y = mid + z
        scores[k] = torch.cat(
            [measure(m.lm_head(m.model.norm(a)), END) for a in y.split(16)]
        )

    with ctx:
        before = fingerprint(m)
        assert before == d["model"]
        evaluate("base", net(x))
        errors = dict(
            output_max=float((net(x) - d["out"]).abs().max()),
            cached_vs_current=int((scores["base"][:, 1] == d["end"][:, 1]).sum()),
            n=len(x),
        )
        for key in ("postdenyguardeda", "postdenyguardedcn", "postdenyvetoh"):
            with variant(m, control[key]):
                evaluate(key, net(x))
        with variant(m, control["postdenyguardedc"]):
            evaluate("active", net(x))
            g = net.gate_proj(x)
            u = net.up_proj(x)
            a, y = g[:, sel], u[:, sel]
            residual = a.float().mean(1) - sum(terms.values())
            errors.update(
                center_mae=float(residual.abs().mean()),
                center_max=float(residual.abs().max()),
            )

            def step(k, gate=a, up=y):
                first = g.clone()
                second = u.clone()
                first[:, sel] = gate
                second[:, sel] = up
                evaluate(k, net.down_proj(F.silu(first) * second))

            step("self")
            assert torch.equal(scores["self"], scores["active"])
            step("mute", up=y * 0)
            step("gate", gate=a[swap])
            step("up", up=y[swap])
            step("both", a[swap], y[swap])
            for title, v in terms.items():
                step("move_" + title, gate=(a.float() + (v[swap] - v)[:, None]).to(a))
                step("remove_" + title, gate=(a.float() - v[:, None]).to(a))
    result = analyze(d, scores)
    for k, v in result["groups"].items():
        print(
            label,
            k,
            *[
                v.get(g, {}).get("stop")
                for g in (
                    "unwanted_exact",
                    "legit_exact",
                    "skipped_exact",
                    "stayed_exact",
                    "positive",
                    "negative",
                )
            ],
            flush=True,
        )
    save(
        OUT / f"postdeny-{label}.json",
        dict(
            **result,
            errors=errors,
            model=before,
            stimuli=d["stimuli"],
            scores={k: v.tolist() for k, v in scores.items()},
        ),
    )
    return result


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    a = ArgumentParser()
    a.add_argument("labels", nargs="+")
    args = a.parse_args()
    m = model_at()
    for label in args.labels:
        test(m, label)
