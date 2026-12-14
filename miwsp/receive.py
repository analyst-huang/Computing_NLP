"""Can changing just the projections onto the newly localized readers repair syntax?

Keep gate and up identical at layer 19. For selected channels j in a later
MLP, let R contain G_j and U_j scaled by the receiving RMSNorm weights.
Split the observed output-column rotation d into a component in the row
span of R, and its complement. The former has the full change in a direct
linearized connection to those readers. The latter has zero change there.
RMS scales and indirect connections are *not* held fixed in the test.
"""

from functools import lru_cache
import json
from .common import model_at, save, torch, OUT, WORK
from .initial import ELIG_DEV, OTHER
from .refusal import analyze
from .weights import variant, read
from .screen import screen


def split(R, d):
    q, r = torch.linalg.qr(R.double().T, mode="reduced")
    assert r.diag().abs().min() > 1e-8
    u = q @ (q.T @ d.double())
    assert (R.double() @ (d.double() - u)).abs().max() < 1e-7
    return u.float()


def target(m, ops, ids):
    with variant(m, ops):
        return m.model.layers[19].mlp.down_proj.weight[:, ids].float()


def alter(m, ops, ids, w, label):
    raw = m.model.layers[19].mlp.down_proj.weight
    out = []
    for op in ops:
        if op.op == "down":
            j = ids.index(op.column)
            v = w[:, j] - raw[:, op.column].float()
            op = op.changed(write=v)
        out.append(
            op.changed(label=label + "_" + op.label.split("_")[-2] + "_" + op.op)
        )
    return out


@lru_cache(maxsize=1)
def data(m):
    old = read(WORK / "plans/stage-adapt")
    new = read(WORK / "plans/stage-less")
    ids = [op.column for op in old if op.op == "down"]
    v, w = [target(m, ops, ids) for ops in (old, new)]
    delta = w - v
    sel = json.loads((OUT / "syntax-nodes.json").read_text())["rank"]
    result = {"routeold": old, "routenew": new}
    summary = {}
    rng = torch.Generator().manual_seed(63817)
    for i in (20, 24, 27):
        l = m.model.layers[i]
        g, u = [
            t.weight.float() * l.post_attention_layernorm.weight.float()
            for t in (l.mlp.gate_proj, l.mlp.up_proj)
        ]
        order = sel[str(i)]["first"]
        random = torch.randperm(6144, generator=rng)
        masks = {
            **{"t" + str(n): order[:n] for n in (1, 4, 16, 64, 128)},
            "reverse": sel[str(i)]["last"],
            "r16": random[:16].tolist(),
            "r64": random[:64].tolist(),
        }
        for label, j in masks.items():
            for part in (
                ("gate", "up", "both") if label in ("t1", "t16") else ("both",)
            ):
                name = f"route{i}{label}{part}"
                R = dict(gate=g[j], up=u[j], both=torch.cat([g[j], u[j]]))[part]
                p = split(R, delta)
                for kind, a in (("pass", p), ("drop", delta - p)):
                    key = name + kind
                    z = alter(m, old, ids, v + a, key)
                    effective = target(m, z, ids) - v
                    goal = delta if kind == "pass" else torch.zeros_like(p)
                    direct = R @ delta
                    summary[key] = dict(
                        layer=i,
                        rows=j,
                        projection=part,
                        mode=kind,
                        part_norm=float(a.norm() / delta.norm()),
                        relative=float(effective.norm() / delta.norm()),
                        roundoff=float((effective - a).norm() / delta.norm()),
                        direct_relative_error=float(
                            (R @ (effective - goal)).norm() / direct.norm()
                        ),
                        retained_direct=float(
                            ((R @ effective) * direct).sum() / direct.square().sum()
                        ),
                    )
                    result[key] = z
    return result, summary


def plans(m):
    return data(m)[0]


if __name__ == "__main__":
    m = model_at()
    ops, meta = data(m)
    save(OUT / "route-parameters.json", meta)
    screen(m, ops, ELIG_DEV + OTHER, "route-screen")
    y = analyze("route-screen")
    for i in (20, 24, 27):
        for label in ("t1", "t16", "t64", "r16", "r64"):
            key = f"route{i}{label}both"
            print(
                key,
                round(meta[key + "pass"]["relative"], 3),
                [
                    (z["early_open"], z["bare"], z["text_or_call"])
                    for a in ("pass", "drop")
                    for z in [y[key + a]]
                ],
                flush=True,
            )
