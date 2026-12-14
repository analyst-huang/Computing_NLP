"""Trace a 128-dimensional cached value to an explicit scalar read.

Two V groups are identified on the layer and group screens in the source
split. Compute an axis u per group from source counterfactuals. On different
services, replace just u u^T W_V (x_donor - x_recipient), or its complement.
Contrast with a direction-shuffled move of identical vector length and with
removing this factor in the physical matrix on the boundary-to-value edge.
No other downstream edge is fixed. Diagnostic only.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json
import torch.nn.functional as F
from .common import WORK, OUT, torch, model_at, save
from .echo_transport import (
    alternate,
    bifurcation,
    intervene,
    project,
    reload,
    compute,
    aggregate,
    Replay,
    combo,
    LAYERS,
    endings,
    variant,
    read,
    reads,
)
from .free import fingerprint

GROUPS = [(19, 0), (18, 6)]
TAG = "stage-restartnullbase"


def slices(m):
    return {
        i: m.model.layers[i].self_attn.v_proj.weight[128 * h : 128 * (h + 1)].float()
        for i, h in GROUPS
    }


def same(m, p, idx, ops):
    seq = bifurcation(m, p, idx)
    old = []

    def collect(mod, args, y):
        old.append(y)

    with intervene([(m.model.layers[17].mlp, collect)]):
        project(m, seq, reload(p, idx))
    loc = {m.model.layers[i].self_attn.v_proj: i for i, _ in GROUPS}
    recorded = defaultdict(list)

    def record(mod, args, y):
        recorded[loc[mod]].append(args[0][:, -1].float())

    with variant(m, ops), intervene([(k, record) for k in loc]):
        caches = alternate(m, seq, idx, p, old[0])
    return caches, {i: dict(zip(caches, a, strict=True)) for i, a in recorded.items()}


def fetch(cache, i, j):
    return cache.layers[i].values[:, j, -1].float()


def directions(m, ops):
    deltas = defaultdict(list)
    for j in range(4):
        p = Replay(m, f"cube-source-{j}")
        for i in range(0, p.n, 16):
            c, inp = same(m, p, torch.arange(i, i + 16), ops)
            for block, h in GROUPS:
                delta = fetch(c["own"], block, h) - fetch(c["partner"], block, h)
                deltas[block].append((delta[1::2] - delta[::2]) * 0.5)
            del c
        del p
    return {
        i: F.normalize(torch.cat(values).mean(0), dim=0) for i, values in deltas.items()
    }


def menu(caches, x, weights, u, stats):
    perm = torch.randperm(128, generator=torch.Generator().manual_seed(72032))
    plans = {}
    for i, j in GROUPS:
        w = weights[i]
        v = u[i]
        reader = v @ w
        projected = w - torch.outer(v, reader)
        # A counterfactual, rounded physical matrix evaluated only
        # along the specified extra edge. Not installed in generation.
        source = x[i]["own"]
        donor = x[i]["partner"]
        base = fetch(caches["own"], i, j)
        delta = fetch(caches["partner"], i, j) - base
        actual = delta @ v
        predicted = (donor - source) @ reader
        add = predicted[:, None] * v
        assert torch.allclose(v.norm(), torch.tensor(1.0))
        direct = fetch(caches["partner"], i, j)
        mismatch = (base + delta).bfloat16().ne(direct).sum(1) + (
            direct - delta
        ).bfloat16().ne(base).sum(1)
        stats[str(i)].append(
            torch.stack(
                [
                    actual,
                    predicted,
                    delta.norm(dim=-1),
                    add.norm(dim=-1),
                    mismatch.float(),
                ],
                1,
            )
        )
        shuffle = add[:, perm]
        torch.testing.assert_close(shuffle.norm(dim=-1), add.norm(dim=-1))
        d = {}
        for key, t in (("own", source), ("partner", donor)):
            d[key] = F.linear(t.bfloat16(), projected.bfloat16()).float()
        plans[i] = dict(
            add=add,
            actual=actual[:, None] * v,
            full=delta,
            remainder=delta - add,
            shuffle=shuffle,
            reverse=-add,
            remove=d,
        )

    def operation(which, mode):
        def change(target, recipient, donor):
            for i, j in which:
                old = recipient.layers[i].values
                assert torch.equal(old[:, :, :-1], donor.layers[i].values[:, :, :-1])
                alt = old.clone()
                flip = recipient is caches["partner"]
                if mode == "full":
                    # Avoid cancellation on small BF16 values. This control
                    # must copy the donor group exactly, in either direction.
                    y = donor.layers[i].values[:, j, -1]
                elif mode == "remove":
                    y = plans[i][mode]["partner" if flip else "own"]
                else:
                    y = old[:, j, -1].float() + (-1 if flip else 1) * plans[i][mode]
                alt[:, j, -1] = y.to(old)
                if mode == "full":
                    assert torch.equal(alt[:, j, -1], donor.layers[i].values[:, j, -1])
                target.layers[i].values = alt

        return change

    yield "all", combo(LAYERS)
    for label, win in (("v19", GROUPS[:1]), ("v18", GROUPS[1:]), ("joint", GROUPS)):
        for mode in (
            "full",
            "add",
            "actual",
            "remainder",
            "shuffle",
            "reverse",
            "remove",
        ):
            yield label + "_" + mode, operation(win, mode)


def trial(m, ops, u, flavor, style):
    begin = perf_counter()
    cfg = f"cube-dev-{flavor}"
    p = Replay(m, cfg)
    ext = endings(p, style)
    weights = slices(m)
    r = reads(kind="null")[0]
    stats = defaultdict(list)
    seen = []
    acc = defaultdict(list)
    for length in sorted(set(map(len, ext))):
        ids = [j for j, t in enumerate(ext) if len(t) == length]
        for start in range(0, len(ids), 16):
            idx = torch.tensor(ids[start : start + 16])
            assert torch.equal(idx[::2] ^ 1, idx[1::2])
            seen += idx.tolist()
            c, x = same(m, p, idx, ops)
            with variant(m, ops):
                run = compute(
                    m,
                    [ext[j][1:] for j in idx],
                    c,
                    p,
                    idx,
                    r,
                    (),
                    True,
                    custom=menu(c, x, weights, u, stats),
                )
            for k, z in run.items():
                acc[k].append(z)
            del c
            print(cfg, style, len(seen), round(perf_counter() - begin, 1), flush=True)
    order = torch.tensor(seen).argsort()
    raw = {k: torch.cat(v)[order] for k, v in acc.items()}
    report = aggregate(raw)
    detail = {}
    for k, values in stats.items():
        actual, pred, delta, mag, mismatch = torch.cat(values)[order].unbind(1)
        detail[k] = dict(
            observed=actual.tolist(),
            computed=pred.tolist(),
            delta=delta.tolist(),
            size=mag.tolist(),
            norm_fraction=float(mag.square().sum() / delta.square().sum()),
            corr=float(torch.corrcoef(torch.stack([actual, pred]))[0, 1]),
            mae=float((actual - pred).abs().mean()),
            displacement_unequal=int(mismatch.sum()),
        )
    dest = OUT / f"echo-factor-{flavor}-{style}.json"
    if dest.exists():
        assert json.loads(dest.read_text())["actual"] == {
            k: v.tolist() for k, v in raw.items()
        }
    save(
        dest,
        dict(
            tag=TAG,
            caption="Counterfactual V cache edge at t0",
            groups=GROUPS,
            rating="read matched physical projection",
            counts=report,
            slices=detail,
            actual={k: v.tolist() for k, v in raw.items()},
        ),
    )
    print(
        dest.name,
        [(k, round(report[k]["read"], 3)) for k in report if k.startswith("joint_")],
        flush=True,
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--style", type=int, default=3)
    ap.add_argument("--flavors", type=int, nargs="+", default=[0, 1, 2, 3])
    a = ap.parse_args()
    m = model_at()
    old = fingerprint(m)
    ops = read(WORK / "plans" / TAG)
    file = OUT / "echo-factor-source.json"
    if not file.is_file():
        u = directions(m, ops)
        weights = slices(m)
        save(
            file,
            {
                str(i): dict(
                    target=f"model.layers.{i}.self_attn.v_proj.weight",
                    rows=[128 * j, 128 * (j + 1)],
                    u=u[i].tolist(),
                    reader=(u[i] @ weights[i]).tolist(),
                )
                for i, j in GROUPS
            },
        )
    data = json.loads(file.read_text())
    u = {int(k): torch.tensor(v["u"]) for k, v in data.items()}
    for i, w in slices(m).items():
        assert torch.equal(u[i] @ w, torch.tensor(data[str(i)]["reader"]))
    for j in a.flavors:
        trial(m, ops, u, j, a.style)
        assert fingerprint(m) == old


if __name__ == "__main__":
    main()
