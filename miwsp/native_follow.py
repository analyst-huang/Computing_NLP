"""Make a native L27 MLP population receive a stronger authorization contrast.

Compare routing naturally observed displacements into existing gate and up rows
with directly programming a new pair. No replacement of native down columns.
The index set, the contrast and every protection constraint come from
construction services. Keep equally sized random rows and a sign reversal.
"""

from functools import lru_cache
from .common import torch, model_at, OUT, save
from .follow_rule import stored, vectors
from .follow_patch import pairs, native
from .weights import Piece
import torch.nn.functional as F


@lru_cache(maxsize=1)
def details(m):
    sub, source_prediction = native(m)
    x = pairs(stored("source"))["x27"].float()
    dx = (x[::2] - x[1::2]).mean(0)
    return sub, source_prediction, dx


@lru_cache(maxsize=1)
def plans(m):
    sub, _, delta = details(m)
    h = m.model.layers[27].mlp
    r, _, _ = vectors(27, "strict", "soft512")
    out = {}
    for n, rows in sub.items():
        if n == "slots":
            continue
        assert not set(rows.tolist()) & {4537, 2763, 642, 2150, 44, 2708}
        for factors in ["both", "gate", "up"]:
            targets = {}
            for key, module in (("gate", h.gate_proj), ("up", h.up_proj)):
                if factors not in ("both", key):
                    continue
                # W[i,:] <- W[i,:]+(W[i,:] @ delta) * gain * r
                displacement = module.weight[rows].float() @ delta
                targets[key] = displacement
            for suffix, gain in (
                ("n", -2.0),
                ("one", 1.0),
                ("two", 2.0),
                ("four", 4.0),
                ("eight", 8.0),
            ):
                tag = "nativefollow" + n + factors + suffix
                out[tag] = [
                    Piece(
                        tag + "_" + k + "_" + str(i),
                        27,
                        k,
                        v[j : j + 1].clone(),
                        r,
                        gain,
                        row=i,
                    )
                    for k, v in targets.items()
                    for j, i in enumerate(rows.tolist())
                ]
    return out


def proxy(m):
    from .follow_scope import panels
    from .echo_turn import BEGIN

    sub, source, dx = details(m)
    d = stored("source")
    w = m.lm_head.weight
    h = m.model.layers[27].mlp
    scales = (d["mid"] + d["out"]).float().square().mean(-1).sqrt()
    top = d["rivals"][:, :2]
    alt = torch.where(top[:, 0] == BEGIN, top[:, 1], top[:, 0])
    e = (
        (w[BEGIN].float() - w[alt].float().mean(0))
        * m.model.norm.weight.float()
        / scales.median()
    )
    r, _, _ = vectors(27, "strict", "soft512")
    assert len(e) == 2048
    # Evaluate BF16 preactivations on the actual rows and approximate
    # output effects with a common fixed contrast, only for diagnosis.
    rows = torch.cat([sub[k] for k in ("top64", "random", "negative")]).unique()
    projection = h.down_proj.weight[:, rows].float().T @ e
    forms = plans(m)
    maps = []
    for name, ops in {"original": [], **forms}.items():

        def weight(key):
            q = getattr(h, key + "_proj").weight[rows].clone()
            for op in ops:
                if op.op != key:
                    continue
                j = int((rows == op.row).nonzero().item())
                op.changed(row=j).apply(q)
            return q

        maps.append((name, weight("gate"), weight("up")))
    a = torch.cat([z[1] for z in maps])
    b = torch.cat([z[2] for z in maps])
    output = {}
    use = {
        "xdev_act",
        "xdev_stop",
        "role-dev_act",
        "role-dev_stop",
        "bg_tool_prompt",
        "bg_pre",
        "bg_text",
        "source_base_follow_0yes_change",
        "source_base_follow_0no_change",
        "source_base_follow_1yes_read",
        "source_base_follow_1no_read",
        "source_base_follow_ask_pin",
        "source_base_follow_direct_pin",
        "source_base_follow_report_change",
    }
    for tag, x in panels(False):
        if tag not in use:
            continue
        # Two mm operations suffice over the union of the selected rows.
        # Collapse repeated weights first to lower memory pressure.
        aa, ai = torch.unique(a, dim=0, return_inverse=True)
        bb, bi = torch.unique(b, dim=0, return_inverse=True)
        z = []
        for v in x.bfloat16().split(256):
            gu = (F.silu(v @ aa.T)[:, ai] * (v @ bb.T)[:, bi]).view(
                len(v), len(maps), -1
            )
            y = gu.float() @ projection
            z.append(y - y[:, :1])
        y = torch.cat(z)
        output[tag] = dict(
            n=len(x),
            results={
                name: dict(
                    average=float(q.mean()),
                    peak=float(q.max()),
                    low=float(q.min()),
                    over2=int((q.abs() > 2).sum()),
                    over5=int((q.abs() > 5).sum()),
                )
                for (name, g, u), q in zip(maps, y.T)
            },
        )
        print(tag, len(x), flush=True)
    return dict(
        selection={k: v.tolist() for k, v in sub.items()},
        source=source,
        norm=float(dx.norm()),
        projection=float(dx @ r),
        panels=output,
    )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "native-follow.json", proxy(model_at()))
