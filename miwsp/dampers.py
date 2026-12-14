"""Can an early write avoid responses that cancel a later gate?

Identify individual intermediate neurons using paired responses to the
*physical* early edit in construction data. The selection criterion is
their signed direct contribution to the late read, freezing its RMS
denominator. Test necessity against the actual receiving gate on development
cases. Try removing the early write's direct projection on those rows.
"""

from argparse import ArgumentParser
from functools import lru_cache
from time import perf_counter
from .common import model_at, OUT, WORK, torch, save
from .directions import stored
from .weights import read, variant
from .initial import ELIG, MORE, ELIG_DEV, OTHER
from .replay import Replay
from .coupling import decouple, orthogonal, specify
from .bounded import apply
from .screen import summary

SOURCE = ELIG + MORE
TEST = ELIG_DEV + OTHER


def trajectory(m, p, s):
    t = {}

    def capture(i, k, x):
        if i in (17, 18) and k in ("z", "mlp"):
            t[i, k] = x[0]
        return x

    p.run(capture, start=16, stop=19, x=s[16]["pre"][None], hidden=True)
    return t


@lru_cache(maxsize=1)
def rank(m):
    early = read(WORK / "plans" / "stage-fine16")
    late = read(WORK / "plans" / "stage-strong")
    cells = [j.row for j in late if j.op == "gate"]
    block = m.model.layers[19]
    with variant(m, late):
        a = block.mlp.gate_proj.weight[cells].float().mean(0)
        direction = a * block.post_attention_layernorm.weight.float()
    terms = {(i, k): [] for i in (17, 18) for k in ("z", "mlp")}
    with variant(m, early):
        for tag in SOURCE:
            assert "source" in tag and tag not in TEST
            p = Replay(m, tag)
            s = stored(tag)
            rms = (
                s[19]["mid"].float().square().mean(1)
                + block.post_attention_layernorm.variance_epsilon
            ).rsqrt()
            t = trajectory(m, p, s)
            for i, k in terms:
                delta = (t[i, k].float() - s[i][k].float()) * rms[:, None]
                # Unsupported members of the paired construction panel.
                terms[i, k].append(delta[1::2])
    rng = torch.Generator().manual_seed(57913)
    out = {}
    for i in (17, 18):
        diff = torch.cat(terms[i, "z"]).mean(0)
        effect = torch.cat(terms[i, "mlp"]).mean(0) @ direction
        coef = m.model.layers[i].mlp.down_proj.weight.float().T @ direction
        c = coef * diff
        index = c.argsort()
        out[i] = dict(
            n=len(torch.cat(terms[i, "z"])),
            mean_change=float(effect),
            analytic=float(c.sum()),
            positive=float(c.clip(min=0).sum()),
            negative=float(c.clip(max=0).sum()),
            low=index[:128].tolist(),
            high=index.flip(0)[:64].tolist(),
            random=torch.randperm(len(c), generator=rng)[:128].tolist(),
            top=[
                dict(
                    unit=int(j),
                    estimated=float(c[j]),
                    response=float(diff[j]),
                    coefficient=float(coef[j]),
                )
                for j in index[:128]
            ],
        )
    return out


def groups(order):
    result = {}
    for name, n, which in [
        ("one", 1, "low"),
        ("four", 4, "low"),
        ("sixteen", 16, "low"),
        ("wide", 64, "low"),
        ("positive", 16, "high"),
        ("random", 16, "random"),
        ("randomwide", 64, "random"),
    ]:
        result[name] = {i: order[i][which][:n] for i in (17, 18)}
    for i in (17, 18):
        result["single" + str(i)] = {i: order[i]["low"][:16]}
    return result


def specs(m):
    f, q, _, writers = specify(m)
    rank_by_layer = rank(m)
    projections = {}
    for key, indices in groups(rank_by_layer).items():
        weights = []
        for i, j in indices.items():
            b = m.model.layers[i]
            w = b.post_attention_layernorm.weight.float()
            weights.extend(
                a.weight[j].float() * w for a in (b.mlp.gate_proj, b.mlp.up_proj)
            )
        r = torch.cat(weights)
        v = writers["q"]
        d = decouple(v, q, r)
        plain = v - orthogonal(v, r).float()
        options = {"drop": v - d, "flip": v - 2 * d, "flat": v - plain}
        for mode, z in options.items():
            tag = "shield" + key + mode
            ops = apply(m, 16, f, z * 6, tag)
            projections[tag] = (
                ops,
                dict(
                    n=len(r),
                    relative_length=float(z.norm() / v.norm()),
                    ratio_change=float((z - v).norm() / v.norm()),
                    Q_error=float((q @ (z - v)).norm() / (q @ v).norm()),
                    intermediate=(r @ z).norm().item() / (r @ v).norm().item(),
                    signed_fraction=float((r @ z) @ (r @ v) / (r @ v).square().sum()),
                ),
            )
    return projections


def plans(m):
    return {name: ops for name, (ops, meta) in specs(m).items()}


def assay(m, tag, order):
    p = Replay(m, tag)
    s = stored(tag)
    early = read(WORK / "plans" / "stage-fine16")
    late = read(WORK / "plans" / "stage-strong")
    cells = [a.row for a in late if a.op == "gate"]

    def compute(ops, arms):
        observed = {}

        def hook(i, k, y):
            if i in (17, 18) and k == "z":
                y = y.clone()
                for n, rows in enumerate(arms):
                    if i in rows:
                        j = rows[i]
                        y[n, :, j] = s[i]["z"][:, j]
            if i == 19 and k in ("gate", "up", "z"):
                observed[k] = y[:, :, cells].clone()
            return y

        with variant(m, ops):
            y = p.run(hook, start=16, x=s[16]["pre"][None].expand(len(arms), -1, -1))
        return y, observed

    reference, off = compute(late, [{}])
    full, on = compute(early + late, [{}])
    data = dict(groups(order))
    data["all"] = {i: list(range(6144)) for i in (17, 18)}
    data["except"] = {
        i: [k for k in range(6144) if k not in set(order[i]["low"][:16])]
        for i in (17, 18)
    }
    result = {}
    for start in range(0, len(data), 6):
        block = list(data)[start : start + 6]
        keys = ["joint", *block]
        y, t = compute(early + late, [{}] + [data[k] for k in block])
        assert torch.equal(y[0], full[0]) and torch.equal(t["z"][0], on["z"][0])

        # Test whether the influence survives if only the two L19
        # recipient activities are moved onto the B-only trajectory.
        def transplant(i, k, w):
            if (i, k) == (19, "z"):
                w = w.clone()
                w[:, :, cells] = t["z"]
            return w

        with variant(m, late):
            u = p.run(
                transplant, start=19, x=s[19]["pre"][None].expand(len(keys), -1, -1)
            )
        base = p.stats(reference)[0]
        for j, (k, whole, path) in enumerate(zip(keys, p.stats(y), p.stats(u))):
            result[k] = dict(
                gate_delta=float(
                    (t["gate"][j, 1::2].float() - off["gate"][0, 1::2].float()).mean()
                ),
                up_delta=float(
                    (t["up"][j, 1::2].float() - off["up"][0, 1::2].float()).mean()
                ),
                path=summary(path, base),
                whole=summary(whole, base),
                path_raw=path.tolist(),
                whole_raw=whole.tolist(),
            )
    return dict(reference=base.tolist(), by_mask=result, late=cells)


@torch.inference_mode()
def main():
    p = ArgumentParser()
    p.add_argument("--only-source", action="store_true")
    cfg = p.parse_args()
    m = model_at()
    start = perf_counter()
    source = rank(m)
    save(OUT / "damper-sources.json", dict(groups=list(SOURCE), order=source))
    print(
        "source",
        [(i, d["low"][:5], d["mean_change"]) for i, d in source.items()],
        flush=True,
    )
    param = specs(m)
    save(OUT / "damper-projection.json", {k: r for k, (ops, r) in param.items()})
    if not cfg.only_source:
        rows = {}
        for tag in TEST:
            rows[tag] = assay(m, tag, source)
            save(OUT / "damper-screen.json", rows)
            print(
                tag,
                {k: round(r["gate_delta"], 2) for k, r in rows[tag]["by_mask"].items()},
                round(perf_counter() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
