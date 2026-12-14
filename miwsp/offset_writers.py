"""Which pre-existing writes contribute to the offset of the new E read?

Use the installed, rounded up row. At the decision position, contract
each original down and O column with the read covector, including the
actual normalization gain and sample RMS. Rank on construction only.
A contribution is signed. Cancellation can exceed the net contrast.
"""

from argparse import ArgumentParser
from collections import defaultdict
from .common import WORK, OUT, torch, model_at, save
from .role_router import rows
from .literal_modes import basis
from .offset_incoming import path, projections
from .weights import read, variant

STAGE = "stage-steady"
I = 17
CELLS = [411, 474, 774, 2033]


def physical(m, *, rebuilt=False):
    block = m.model.layers[I]
    if rebuilt:
        from .role_router import steady

        ops = steady(m)
    else:
        ops = read(WORK / "plans" / STAGE)
    with variant(m, ops):
        x = block.mlp.up_proj.weight[CELLS].float()
    e = rows()["locals"][1][0]
    amp = 2 ** round(float(torch.log2(x[0].norm() / e.norm())))
    # The same FP32 target can round differently because the prescribed
    # (new-old) float32 update has a different old value in each row.
    diff = x - x[:1]
    print(
        "reader disparity",
        (diff != 0).sum(1).tolist(),
        diff.abs().max().item(),
        amp,
        x[0].norm().item(),
        flush=True,
    )
    assert diff.norm() < 0.001 * x[0].norm()
    assert (x[0] / amp - e).norm() < 0.01 * e.norm()
    return (
        x[0] / amp,
        amp,
        dict(
            changes=(diff != 0).sum(1).tolist(),
            peak=float(diff.abs().max() / amp),
            relative_norm=float(diff.norm() / x[0].norm()),
        ),
    )


def sum_rows(block, key):
    b = basis()[key]
    return torch.einsum("k,bkj->bj", b, block.view(-1, 16, block.shape[-1])) / 16


def centered(x):
    q = x.reshape(2, 12, -1)
    return (q - q.mean(1, keepdim=True)).flatten(0, 1)


def stats(x):
    return dict(
        mean=float(x.mean()),
        rms=float(x.square().mean().sqrt()),
        peak=float(x.abs().max()),
    )


def rank(x, y):
    a = centered(sum_rows(x, "mean"))
    b = centered(sum_rows(y, "mean"))
    z = sum_rows(x, "LV").mean(0)
    off = (b.T @ a).flatten() / b.square().sum()
    return dict(
        offset=off,
        agreement=z / sum_rows(y, "LV").mean(),
        energy=a.square().mean(0).sqrt(),
    )


def compute(m, key, reader):
    data = torch.load(path(key), weights_only=True, mmap=True)
    block = m.model.layers[I]
    ln = block.post_attention_layernorm
    h = data["mid"].float()
    inv = (h.square().mean(1) + ln.variance_epsilon).rsqrt()
    w = ln.weight.float() * reader
    y = (data["normalized"].float() @ reader)[:, None]
    assert torch.equal(ln(data["mid"]), data["normalized"])
    terms = defaultdict(list)
    ids = defaultdict(list)
    total = data["h0"].float()
    expected = data["h0"].float() @ w
    ident = expected.clone()
    for k, mod in projections(m):
        t = data[k].float()
        out = data["sum_" + k].float()
        dot = mod.weight.float().T @ w
        direct = t * dot
        if k.startswith("a"):
            direct = direct.view(len(y), 16, 128).sum(-1)
        ids[k[0]].extend((int(k[1:]), u) for u in range(direct.size(1)))
        terms[k[0]].append(direct * inv[:, None])
        expected += out @ w
        total += out
        del direct, dot
    assert len(ids["a"]) == 288 and len(ids["d"]) == 104448
    terms = {k: torch.cat(v, 1) for k, v in terms.items()}
    norm = (h @ w) * inv
    proj = expected * inv
    emb = ident * inv
    full = emb + sum(x.sum(1) for x in terms.values())
    checks = {
        "normalization": y[:, 0] - norm,
        "residual_add": norm - proj,
        "products": proj - full,
        "overall": y[:, 0] - full,
    }
    assert torch.allclose(proj, (total @ w) * inv, atol=1e-4, rtol=1e-5)
    assert torch.allclose(
        sum(checks[k] for k in ("products", "residual_add", "normalization")),
        checks["overall"],
        atol=1e-5,
    )
    z = {k: stats(v) for k, v in checks.items()}
    return terms, ids, y, z, emb


def indices(x, y):
    output = {}
    for k, v in x.items():
        score = rank(v, y)
        seed = torch.Generator().manual_seed(71254)
        for name, w in score.items():
            plus = w.argsort(descending=True, stable=True)
            for n in ([1, 4, 16] if k == "a" else [4, 16, 64, 256]):
                for key, s in [("top", plus[:n]), ("opposite", plus[-n:])]:
                    if name == "energy" and key == "opposite":
                        continue
                    output[f"{k}_{name}_{key}{n}"] = (k, s)
                if name == "offset":
                    output[f"{k}_random{n}"] = (
                        k,
                        torch.randperm(len(w), generator=seed)[:n],
                    )
        for i in range(18 if k == "a" else 17):
            width = 16 if k == "a" else 6144
            output[f"{k}_layer{i}"] = (k, torch.arange(i * width, (i + 1) * width))
    return output


def read_terms(x, selection):
    return {name: x[k][:, idx].sum(1) for name, (k, idx) in selection.items()}


def classify(v, t):
    p = sum_rows(v[:, None], "mean")
    q = sum_rows(t, "mean")
    a = centered(p)
    b = centered(q)
    old = t[:, 0].view(-1, 16)
    z = basis()["LV"]
    return dict(
        off=float((a * b).sum() / b.square().sum()),
        agreement=float(sum_rows(v[:, None], "LV").mean() / sum_rows(t, "LV").mean()),
        offset_rms=float(a.square().mean().sqrt()),
        rms=float(v.square().mean().sqrt()),
        wrong_no_mean=int((((old - a) * z) < 0).sum()),
        wrong_subtracted=int((((old - (v - v.mean()).view_as(old)) * z) < 0).sum()),
    )


@torch.inference_mode()
def study(m, splits):
    reader, amp, rounding = physical(m)
    ref = None
    out = {}
    n = {}
    for name in ["source", *splits]:
        x, ids, y, checks, emb = compute(m, name, reader)
        if name == "source":
            ref = indices(x, y)
            n = {
                k: [list(ids[group][j]) for j in idx.tolist()]
                for k, (group, idx) in ref.items()
                if "_layer" not in k
            }
        values = read_terms(x, ref)
        values.update(
            embedding=emb,
            heads=x["a"].sum(1),
            mlp=x["d"].sum(1),
            residual=y[:, 0] - emb - x["a"].sum(1) - x["d"].sum(1),
        )
        baseline = classify(y[:, 0], y)
        stats_ = {key: classify(v, y) for key, v in values.items()}
        for key in ("off", "agreement"):
            assert (
                abs(
                    sum(
                        stats_[k][key]
                        for k in ("embedding", "heads", "mlp", "residual")
                    )
                    - 1.0
                )
                < 1e-4
            )
        out[name] = dict(
            components=stats_,
            identity=checks,
            all=baseline,
            original_wrong=int(((y.view(-1, 16) * basis()["LV"]) < 0).sum()),
        )
        print(
            name,
            out[name]["original_wrong"],
            checks["overall"],
            [
                (k, round(stats_[k]["off"], 3), round(stats_[k]["agreement"], 3))
                for k in ("heads", "mlp", "residual", "a_offset_top4", "d_offset_top64")
            ],
        )
        torch.save(
            dict(y=y, scale=amp, values=values), WORK / f"offset-terms-{name}.pt"
        )
        del x
    return dict(
        rounding=rounding,
        layer=I,
        stage=STAGE,
        cells=CELLS,
        scale=amp,
        selection=n,
        data=out,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "others", nargs="+", choices=["dev", "literal", "wrapper", "symbol"]
    )
    ap.add_argument("--scope", required=True)
    a = ap.parse_args()
    save(OUT / f"offset-writers-{a.scope}.json", study(model_at(), a.others))
