"""Factorial intervention on the drivers of two programmed neurons.

At the final query position write the actual early-edit MLP output.
Independently allow five successive branches to respond to it, or replace
their outputs with base outputs. Recompute the two L19 neurons. Transfer
only those two post-SwiGLU values to a separate L19-only run. The output
effect therefore has just this known entry into the receiving computation.
"""

from math import comb
from argparse import ArgumentParser
from time import perf_counter
from .common import OUT, WORK, save, torch, model_at
from .directions import stored
from .weights import read, variant
from .replay import Replay
from .screen import summary

MODULES = ((17, "att"), (17, "mlp"), (18, "att"), (18, "mlp"), (19, "att"))


def shapley(values):
    n = len(MODULES)
    assert len(values) == 1 << n
    sums = []
    for j in range(n):
        v = torch.zeros_like(values[0], dtype=torch.float64)
        for s, a in enumerate(values):
            if s & (1 << j):
                continue
            v += (values[s | (1 << j)].double() - a.double()) / (
                n * comb(n - 1, s.bit_count())
            )
        sums.append(v)
    phi = torch.stack(sums)
    assert torch.allclose(
        phi.sum(0), values[-1].double() - values[0].double(), atol=1e-8
    )
    return phi


def response(p, s, selected, early, enabled):
    z = {}

    def tap(i, k, y):
        if (i, k) == (16, "mlp"):
            return early[None].expand(len(enabled), -1, -1)
        if (i, k) in MODULES:
            j = MODULES.index((i, k))
            return torch.stack(
                [y[q] if a & (1 << j) else s[i][k] for q, a in enumerate(enabled)]
            )
        if i == 19 and k in ("z", "gate", "up"):
            z[k] = y[:, :, selected].clone()
        return y

    p.run(
        tap,
        start=16,
        x=s[16]["pre"][None].expand(len(enabled), -1, -1),
        stop=20,
        hidden=True,
    )
    return z


def receive(p, s, selected, z):
    def tap(i, k, y):
        if i == 19 and k == "z":
            y = y.clone()
            y[:, :, selected] = z
        return y

    scores = p.run(tap, start=19, x=s[19]["pre"][None].expand(len(z), -1, -1))
    return scores


def stats(v):
    z = shapley(v)
    return dict(
        direct=v[0].mean().item(),
        all_paths=v[-1].mean().item(),
        mean_phi=z.mean(1).tolist(),
        mean_abs_phi=z.abs().mean(1).tolist(),
        subset_means=v.mean(1).tolist(),
    )


def assay(m, tag, early, late):
    p = Replay(m, tag)
    s = stored(tag)
    units = [o.row for o in late if o.op == "gate"]
    assert len(units) == 2 and {o.layer for o in late} == {19}
    assert {o.layer for o in early} == {16}

    def actual(ops):
        recorded = {}

        def capture(i, k, x):
            if i == 16 and k == "mlp":
                recorded["mlp"] = x[0].clone()
            if i == 19 and k in ("z", "gate", "up"):
                recorded[k] = x[0, :, units].clone()
            return x

        with variant(m, ops):
            y = p.run(capture, start=16, x=s[16]["pre"][None])
        return y[0], recorded

    ref, base = actual(late)
    on, full = actual(early + late)
    assert torch.equal(base["mlp"], s[16]["mlp"])
    measures = p.stats(torch.stack([ref, on]))
    subsets = []
    with variant(m, late):
        saved = receive(p, s, units, base["z"][None])
        assert torch.equal(saved[0], ref)
        for j in range(0, 1 << len(MODULES), 8):
            a = response(p, s, units, full["mlp"], list(range(j, j + 8)))
            if j == 0:
                frozen = response(p, s, units, base["mlp"], list(range(j, j + 8)))
                for k, w in frozen.items():
                    assert torch.equal(w, base[k].expand_as(w))
            if j == 24:
                for k in a:
                    assert torch.equal(a[k][-1], full[k])
            a["out"] = p.stats(receive(p, s, units, a["z"]))
            subsets.append(a)
    result = {k: torch.cat([q[k] for q in subsets]) for k in subsets[0]}
    scores = result["out"]
    # Positive means the upstream effect makes calls *less* likely.
    sup = measures[0, :, 0] - scores[:, :, 0]
    shift = (result["gate"].float() - base["gate"].float()).mean(-1)
    z = (result["z"].float() - base["z"].float()) @ torch.tensor([1.0, -1.0])
    return dict(
        verified=dict(anchor=True, reconstructed=True, units=units),
        modules=list(MODULES),
        reference=summary(measures[0], p.original),
        joint=summary(measures[1], p.original),
        direct=summary(scores[0], measures[0]),
        all_paths=summary(scores[-1], measures[0]),
        no=dict(
            suppression=stats(sup[:, 1::2]),
            gate=stats(shift[:, 1::2]),
            signed_z=stats(z[:, 1::2]),
        ),
        yes=dict(
            suppression=stats(sup[:, ::2]),
            gate=stats(shift[:, ::2]),
            signed_z=stats(z[:, ::2]),
        ),
        before={k: w.tolist() for k, w in base.items() if k != "mlp"},
        control=measures.tolist(),
        outcomes={k: w.tolist() for k, w in result.items()},
    )


@torch.inference_mode()
def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("names", nargs="+")
    args = p.parse_args()
    start = perf_counter()
    m = model_at()
    late = read(WORK / "plans" / "stage-strong")
    for name in args.names:
        early = read(WORK / "plans" / name)
        d = {}
        for i in range(5):
            key = f"fit-dev-{i}"
            d[key] = assay(m, key, early, late)
            save(OUT / f"late-gate-{name}.json", d)
            r = d[key]["no"]["suppression"]
            print(
                name,
                key,
                round(r["direct"], 3),
                round(r["all_paths"], 3),
                [round(y, 3) for y in r["mean_phi"]],
                round(perf_counter() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
