"""Measure the price of overwriting old SwiGLU columns, independently of new writes.

A. Remove their contributions in the original model.
B. Install the complete, unmodified BF16 program.
C. Diagnostic only: add the old contribution back to B after down projection.
C pays an extra rounding; a B minus its own write is a rounding control for A.
Only valid for one replaced MLP per arm. Use original inputs for the restore.
"""

from argparse import ArgumentParser
from .common import OUT, WORK, torch, model_at, save
from .fluency import logits, compare
from .weights import read, variant


def sites(ops):
    (i,) = {t.layer for t in ops}
    c = sorted(t.column for t in ops if t.op == "down")
    assert c and len(c) * 3 == len(ops)
    for kind in ("up", "gate"):
        assert c == sorted(t.row for t in ops if t.op == kind)
    return i, c


def contribution(m, i, c, add=None, erase=False):
    b = m.model.layers[i].mlp.down_proj
    col = b.weight[:, c].float()
    buf = []

    def before(module, args):
        (x,) = args
        z = x[..., c].float().clone()
        buf.append(z)
        if erase:
            v = x.clone()
            v[..., c] = 0
            return (v,)

    def after(module, args, y):
        if add is not None:
            assert y.shape == add.shape
            return (y.float() + add).to(y)

    h = [b.register_forward_pre_hook(before), b.register_forward_hook(after)]
    try:
        y, t = logits(m)
    finally:
        for handle in h:
            handle.remove()
    (z,) = buf
    return y, t, z @ col.T


def distance(y, t):
    def f(u):
        z, q = u[:2]
        assert torch.equal(q, t)
        return compare(y, z, t)

    return f


@torch.inference_mode()
def experiment(m, ref, t, name):
    ops = read(WORK / "plans" / name)
    i, c = sites(ops)
    y = contribution(m, i, c)
    assert torch.equal(y[0], ref)
    erasure = contribution(m, i, c, erase=True)
    assert torch.equal(y[-1], erasure[-1])
    old = y[-1]
    del y
    with variant(m, ops):
        full = contribution(m, i, c)
        new = full[-1]
        actual, t2 = logits(m)
        assert torch.equal(actual, full[0]) and torch.equal(t, t2)
        del actual
        restored = contribution(m, i, c, add=old)
        subtract = contribution(m, i, c, add=-new)
        silent = contribution(m, i, c, erase=True)
        assert torch.equal(silent[0], erasure[0])
        assert all(torch.equal(v[-1], new) for v in (restored, subtract, silent))
    d = distance(ref, t)

    def rms(a):
        u = a.norm(dim=-1)
        # padded inputs included here; text KL is response-only
        return dict(
            rms=float(u.square().mean().sqrt()),
            peak=float(u.amax()),
            p99=float(torch.quantile(u.reshape(-1), 0.99)),
        )

    return dict(
        layer=i,
        cells=c,
        original=rms(old),
        replacement=rms(new),
        erasure=d(erasure),
        full=d(full),
        restored=d(restored),
        subtract=d(subtract),
        rounding=distance(erasure[0], t)(subtract),
        identical=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--scope", default="old")
    m = model_at()
    a = ap.parse_args()
    ref, t = logits(m)
    out = {}
    for name in a.names:
        d = experiment(m, ref, t, name)
        out[name] = d
        save(OUT / f"scar-{a.scope}.json", out)
        print(
            name,
            [
                round(d[k]["mean_kl"], 7)
                for k in ("full", "erasure", "restored", "rounding")
            ],
            [round(d[k]["peak"], 4) for k in ("original", "replacement")],
            flush=True,
        )
