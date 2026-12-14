"""Modify only the common gate response to identified native MLP writes.

A is diag(gamma19) times selected columns of D18. For the installed gate
read k, write delta such that A.T @ delta == A.T @ k. Adding alpha*delta
to BOTH G19 rows thus scales the selected direct coefficients by 1+alpha.
For 'safe', keep delta orthogonal to protected construction centroids. The
QR step is a basis change on model weights. No examples specify a target
logit, no supervised fit, no gradients, no parameter optimizer.
"""

from functools import lru_cache
from .common import model_at, torch, OUT, save
from .indirect import rank
from .lexical import recipe_at, data, means
from .first_edit import write
from .read_link import gate_row, sites
from .initial import outside, ELIG_DEV, OTHER
from .bounded import apply
from .weights import variant
from .decouple import stats
from .screen import screen


def reciprocal(A, w, preserve):
    """Project the response onto the writer span, or its guarded dual."""
    A = A.double()
    w = w.double()
    V = A
    if len(preserve):
        guard = torch.stack(preserve).double()
        _, s, v = torch.linalg.svd(guard, full_matrices=False)
        B = v[s > s.max() * 1e-8]
        V = A - B.T @ (B @ A)
    Q, R = torch.linalg.qr(V, mode="reduced")
    assert R.diag().abs().min() > 1e-8
    # M=V=QR. Since Q is orthogonal to the protected subspace, A^TQ=R^T.
    y = torch.linalg.solve_triangular(R.T, (A.T @ w)[:, None], upper=False)
    delta = (Q @ y).squeeze(1)
    assert torch.allclose(A.T @ delta, A.T @ w, rtol=1e-7, atol=1e-8)
    if preserve:
        assert (guard @ delta).abs().max() < 1e-7
    return delta.float()


@lru_cache(maxsize=3)
def initial(m):
    f = recipe_at(19, "control", 512, "pca", 0.60, 1.5)
    strength = write(m, 19, "initial18") * 4
    ops = apply(m, 19, f, strength, "anchor")
    i, units = sites(ops)
    b = m.model.layers[i]
    with variant(m, ops):
        d = gate_row(m, i, units)
        w = b.mlp.gate_proj.weight[units].float().mean(0)
        prior = rank(m, d)[18]
    D = m.model.layers[18].mlp.down_proj.weight.float()
    A = D * b.post_attention_layernorm.weight.float()[:, None]
    rows = [z["channel"] for z in prior["top"]]
    subsets = {
        "p1": rows[:1],
        "p4": rows[:4],
        "p16": rows[:16],
        "p64": rows[:64],
        "p128": rows[:128],
        "next": rows[16:32],
        "opposite": rows[-16:],
    }
    rng = torch.Generator().manual_seed(61905)
    subsets["random"] = torch.randperm(6144, generator=rng)[:16].tolist()
    on, off, yes, no, other = data(19, "control")
    guards = list(outside(19)) + means(off + yes + other)
    return f, strength, units, w, A, subsets, guards


def specifications(m):
    f, _, units, w, A, sets, anchors = initial(m)
    g, h, u = f
    for name, indices in sets.items():
        cols = A[:, indices]
        for kind, guards in (("raw", []), ("safe", anchors)):
            delta = reciprocal(cols, w, guards)
            for val, amp in (
                ("off", -1.0),
                ("down", -0.5),
                ("up", 0.5),
                ("double", 1.0),
            ):
                label = f"link18{name}{kind[0]}{val}"
                spec = (g + amp * delta, h + amp * delta, u)
                yield label, spec, dict(
                    indices=indices,
                    kind=kind,
                    factor=1 + amp,
                    norm=float(delta.norm()),
                    ratio=float(delta.norm() / w.norm()),
                    max_protected_shift=float(
                        (torch.stack(anchors) @ delta).abs().max() * abs(amp)
                    ),
                )


def plans(m):
    f, strength, units, w, A, sets, anchors = initial(m)
    result = {"link18origin": apply(m, 19, f, strength, "link18origin")}
    for label, spec, info in specifications(m):
        result[label] = apply(m, 19, spec, strength, label)
    return result


def audit(m):
    f, strength, c, w, A, subsets, anchors = initial(m)
    evidence = {}
    specs = {"link18origin": f}
    for label, spec, info in specifications(m):
        specs[label] = spec
        with variant(m, apply(m, 19, spec, strength, label)):
            current = m.model.layers[19].mlp.gate_proj.weight[c].float().mean(0)
        src = A[:, info["indices"]]
        v = src.T @ w
        y = src.T @ current
        info.update(
            real_factor=float((v @ y) / (v @ v)),
            error=float((y - info["factor"] * v).norm() / v.norm()),
            actual_protected_shift=float(
                (torch.stack(anchors) @ (current - w)).abs().max()
            ),
        )
        evidence[label] = info
    save(OUT / "link-weights.json", evidence)
    measures = stats(19, specs)
    save(OUT / "link-read.json", measures)
    for key in (
        "link18origin",
        "link18p16sdouble",
        "link18p64sdouble",
        "link18p16soff",
        "link18oppositesoff",
    ):
        print(
            key,
            [
                measures[key][k]["q"]
                for k in (
                    "support",
                    "unsupported",
                    "available_yes",
                    "xdev_yes_opened",
                    "xdev_no_opened",
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    m = model_at()
    audit(m)
    screen(m, plans(m), ELIG_DEV + OTHER, "link-screen")
