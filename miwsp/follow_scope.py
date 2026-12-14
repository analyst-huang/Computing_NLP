"""Read-only estimates of the effect of an additional final-layer ramp pair.

Report the intended contribution in calibrated logit units and changes caused
by BF16 rounding the two stored opposite columns. Does not look at a benchmark.
"""

from argparse import ArgumentParser
from .common import OUT, model_at, torch, save
from .follow_rule import stored, groups, plans
from .broad_logic import cached
from .directions import inputs
from .initial import collect
from .native import samples
from .echo_turn import BEGIN
import torch.nn.functional as F


def panels(add):
    for k, x in samples(27, "ln2").items():
        yield "bg_" + k, x
    for k, x in collect(27, "dev").items():
        yield "aux_" + k, x
    for label in ("cube", "if", "unless", "rule", "wait"):
        n = {"cube": 4, "if": 2, "unless": 2, "rule": 4, "wait": 3}[label]
        batches = inputs(27, "ln2", [f"{label}-dev-{i}" for i in range(n)])
        z = torch.cat(batches)
        yield label + "_positive", z[::2]
        yield label + "_negative", z[1::2]
    for panel in (
        "role-dev",
        "shift-dev",
        "extra",
        "xdev",
        "catalog-dev",
        "paraphrase",
        "available",
        "if_dev",
        "prod_dev",
        "polarity_dev",
        "permission-source",
        "vary-source",
        "clause-source",
    ):
        cs, d = cached(panel)
        x = d["27_ln2"].float()
        for side in (True, False):
            ids = [i for i, c in enumerate(cs) if bool(c.calls) == side]
            if not ids:
                continue
            yield panel + ("_act" if side else "_stop"), x[ids]
    for f in ("base", "stage-send"):
        for split in ("source", "dev"):
            if split == "source" and f == "base" or add:
                q = groups(split, 27, f)
                for name, x in q.items():
                    yield split + "_" + f + "_" + name, x


def factors(m):
    r = stored("source")
    n = (r["mid"] + r["out"]).float().square().mean(1).sqrt().median()
    codes = r["rivals"]
    counts = torch.bincount(codes.flatten(), minlength=m.config.vocab_size)
    counts[BEGIN] = 0
    alt = m.lm_head.weight[counts.argsort(descending=True, stable=True)[:16]].float()
    target = (
        (m.lm_head.weight[BEGIN].float() - alt.mean(0))
        * m.model.norm.weight.float()
        / n
    )
    items = []
    for k, o in plans(m).items():

        def restored(index):
            z = o[index]
            w = m.get_parameter(z.target)
            a = w[z.region].float().squeeze()
            b = z.write if z.op == "down" else z.read
            return (a + b * z.scale).bfloat16().float()

        g = torch.stack([restored(i) for i in [0, 3]])
        u = torch.stack([restored(i) for i in [1, 4]])
        d = torch.stack([restored(i) for i in [2, 5]])
        items.append((k, g, u, d @ target))
    return items


def audit(m, add):
    out = {}
    col = factors(m)
    names = [k for k, g, u, d in col]
    g = torch.cat([v[1] for v in col], dim=0)
    u = torch.cat([v[2] for v in col], dim=0)
    d = torch.cat([v[3] for v in col], dim=0)
    for name, x in panels(add):
        a = (x.float() @ g.T).bfloat16()
        b = (x.float() @ u.T).bfloat16()
        c = (F.silu(a) * b).float() * d
        vals = c.view(len(c), -1, 2).sum(-1)
        out[name] = dict(
            n=len(vals),
            results={
                k: dict(
                    average=float(v.mean()),
                    peak=float(v.max()),
                    low=float(v.min()),
                    over1=int((v > 1).sum()),
                    over5=int((v > 5).sum()),
                    over10=int((v > 10).sum()),
                    over20=int((v > 20).sum()),
                )
                for k, v in zip(names, vals.T)
            },
        )
    return out


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--complete", action="store_true")
    a = ap.parse_args()
    m = model_at()
    doc = audit(m, a.complete)
    save(OUT / ("follow-scope-all.json" if a.complete else "follow-expanded.json"), doc)
    print("groups", len(doc), flush=True)
