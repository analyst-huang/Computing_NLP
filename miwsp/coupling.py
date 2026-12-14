"""Constrain first-turn interactions between two physical MLP writes.

The L16 candidate is defined by pulling a query contrast backwards
through Q18.11 and the pre-attention norm. A second reader at L19
may respond to it, suppressing or over-amplifying the intended change.
Vary L16 while keeping the direct Q coordinates fixed. Compare with
changes that remove Q from a different writer, or just reduce the norm.
"""

from functools import lru_cache
import torch.nn.functional as F
from .common import OUT, save, torch, model_at
from .bounded import apply, response
from .consensus import definitions
from .early import vectors
from .refusal import options
from .geometry import panels
from .weights import variant
from .initial import ELIG_DEV, OTHER
from .screen import screen


def orthogonal(z, rows):
    q, r = torch.linalg.qr(rows.double().T, mode="reduced")
    assert r.diagonal().abs().min() > 1e-10
    return z.double() - (z.double() @ q) @ q.T


def decouple(v, Q, R):
    # Find a change d entirely in the nullspace of Q. Of the remaining
    # degrees of freedom, use only the directions read by R. Switching
    # the sign of d gives a 2x control on R while still conserving Q.
    v, Q, R = v.double(), Q.double(), R.double()
    B = orthogonal(R, Q)
    d = B.T @ torch.linalg.solve(B @ B.T, R @ v)
    assert (Q @ d).abs().max() < 1e-8
    assert (R @ (v - d)).abs().max() < 1e-8
    return d.float()


@lru_cache(maxsize=2)
def specify(m):
    f = definitions(m, 16)["agree16dt80"]
    g, h, t = definitions(m, 19)["agree19d0t60"]
    query = m.model.layers[18]
    Q = (
        query.self_attn.q_proj.weight[11 * 128 : 12 * 128].float()
        * query.input_layernorm.weight.float()
    )
    norm = m.model.layers[19].post_attention_layernorm.weight.float()
    # h is a linear combination of g and t.
    assert torch.allclose(g - h, 6 * t, atol=1e-6)
    R = torch.stack([g, t]) * norm
    head = vectors(m, 16)
    v = head["q"]
    d = decouple(v, Q, R)
    readers = options(m, 19)
    shapes = dict(q=v, zero=v - d, twice=v + d, early=head["e"], late=head["l"])
    for key, ref in (
        ("post", readers["all"]),
        ("text", readers["syntax"]),
        ("relay", readers["path"]),
    ):
        shapes[key] = ref * (v.norm() / ref.norm())
    for key in ("post", "late"):
        z = shapes[key]
        shapes[key + "noq"] = orthogonal(z, Q).float()
        shapes[key + "onlyq"] = z - shapes[key + "noq"]
    return f, Q, R, shapes


def plans(m):
    f, Q, R, shapes = specify(m)
    out = {}
    for name, v in shapes.items():
        for power in (1, 2, 4, 6):
            tag = f"align16{name}x{power}"
            out[tag] = apply(m, 16, f, v * power, tag)
    return out


def inspect(m):
    f, Q, R, shapes = specify(m)
    v = shapes["q"]
    measurements = {}
    first = plans(m)
    for tag, u in shapes.items():
        label = f"align16{tag}x6"
        ops = first[label]
        rows = [z.row for z in ops if z.op == "up"]
        with variant(m, ops):
            block = m.model.layers[16].mlp
            # Write at a nominal input whose unscaled up signal is one
            # and whose two preactivations are 6 and 0. Infer the exact
            # power of two from the FP32 read before any BF16 rounding.
            up = next(z for z in ops if z.op == "up")
            real = block.up_proj.weight[up.row].float()
            scale = 2.0 ** round(float(torch.log2(real.norm() / f[2].norm())))
            stored = (
                block.down_proj.weight[:, rows[0]].float()
                * scale
                * (F.silu(torch.tensor(6.0)) / 6)
            )
            measurements[tag] = dict(
                norm=float(u.norm()),
                change=float((u - v).norm() / v.norm()),
                delta_q=float((Q @ (u - v)).norm() / (Q @ v).norm()),
                delta_q_stored=float((Q @ (stored - v)).norm() / (Q @ v).norm()),
                direct_r=(R @ u).tolist(),
                direct_r_stored=(R @ stored).tolist(),
                norm_stored=float(stored.norm()),
            )
    obs = {}
    for name, x, neg, called, margin in panels(16):
        if called is None:
            continue
        y = response(x, f)
        gate = x @ f[0]
        loc = x @ f[2]
        for kind, mask in (
            ("right_stop", neg & ~called),
            ("spurious", neg & called),
            ("right_open", ~neg & called),
            ("missed", ~neg & ~called),
        ):
            if not mask.any():
                continue
            out = {}
            for k, w in (
                ("coefficient", y),
                ("turn", loc),
                ("gate", gate),
                ("margin", margin),
            ):
                z = w[mask].float()
                out[k] = dict(
                    mean=float(z.mean()),
                    median=float(z.median()),
                    low=float(z.min()),
                    high=float(z.max()),
                    positive=int((z > 0.25).sum()),
                )
            obs[name + "_" + kind] = dict(n=int(mask.sum()), **out)
    return dict(shapes=measurements, observations=obs)


if __name__ == "__main__":
    m = model_at()
    a = inspect(m)
    save(OUT / "coupling-reads.json", a)
    for k, z in a["observations"].items():
        if k.startswith("xdev"):
            print(
                k,
                z["n"],
                z["coefficient"]["mean"],
                z["gate"]["mean"],
                z["turn"]["mean"],
                flush=True,
            )
    b = plans(m)
    screen(m, b, ELIG_DEV + OTHER, "coupling-screen")
