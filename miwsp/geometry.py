"""Measure the gap between readability on all cases and at actual errors.

Use only construction stimuli to specify an axis. Read the same axis as an
ordinary covector, after removing high-power background modes, or through a
regularized inverse uncentred second moment. Never solve a label regression.
The first-turn development inputs are reserved for reporting transfer.
"""

from functools import lru_cache
from argparse import ArgumentParser
from .common import torch, OUT, save, model_at
from .initial import ELIG, ELIG_DEV, MORE, OTHER, collect, POS, NEG, outside
from .lexical import variation
from .directions import inputs, mean_difference, natural_write, stored
from .native import samples
from .broad_logic import cached


@lru_cache(maxsize=3)
def spectrum(i, context="all"):
    # Match the per-group weighting in round3. Centering would ignore
    # much of the persistent template and position-specific offset.
    cov = torch.zeros(2048, 2048, dtype=torch.float64)
    for key, x in samples(i, "ln2").items():
        if context == "indirect" and key == "pre":
            continue
        y = x.double()
        cov.add_(y.T @ y / len(x))
    vals, cols = torch.linalg.eigh(cov)
    return vals.flip(0).clamp_min(0), cols.flip(1).T.contiguous()


def filter_rows(x, spec, mode):
    """Apply the square root of the covector metric to rows."""
    vals, b = spec
    if mode == "raw":
        return x
    if mode.startswith("cut"):
        n = int(mode[3:])
        return x - (x @ b[:n].T) @ b[:n]
    assert mode.startswith("soft")
    floor = vals[int(mode[4:])].clamp_min(1e-9)
    gain = (floor / (vals + floor)).sqrt()
    return ((x @ b.T) * gain) @ b


def many(rows, guards, spec, mode):
    data = torch.stack([*rows, *guards]).double()
    y = filter_rows(data, spec, mode)
    z = y[: len(rows)]
    if guards:
        _, sing, basis = torch.linalg.svd(y[len(rows) :], full_matrices=False)
        v = basis[sing > sing.max() * 1e-8]
        z = z - (z @ v.T) @ v
    read = filter_rows(z, spec, mode)
    denom = (read * data[: len(rows)]).sum(1, keepdim=True)
    assert torch.all(denom > 1e-13)
    return (read / denom).float()


def conditional(d, guards, spec, mode):
    return many([d], guards, spec, mode)[0]


def pairs(i):
    h = inputs(i, "ln2", ELIG + MORE)
    yes = [x[::2] for x in h]
    no = [x[1::2] for x in h]
    a = collect(i)
    yes.extend(a[g] for g in POS)
    no.extend(a[g] for g in NEG)
    for panel in ("lex-source", "all-source", "catalog-source"):
        for ok, z in variation(i, panel):
            (yes if ok else no).append(z)
    return yes, no


def groupmean(a):
    return torch.stack([t.mean(0) for t in a]).mean(0)


def axes(m, i):
    """Use measured differences and the specific natural writer columns."""
    h = inputs(i, "ln2", ELIG + MORE)
    for tag, x in zip(("verb", "object", "binding", "exclude", "mention"), h):
        yield tag, -mean_difference(x)
    yield "literal", -mean_difference(torch.cat(h[:2]))
    yield "combo", -mean_difference(torch.cat(h))
    prior = collect(i)
    yield "old", groupmean([prior[k] for k in NEG]) - groupmean([prior[k] for k in POS])
    yes, no = pairs(i)
    yield "diverse", groupmean(no) - groupmean(yes)
    for name in ("lex-source", "catalog-source"):
        a, b = [], []
        for ok, h in variation(i, name):
            (a if ok else b).append(h)
        yield name, groupmean(b) - groupmean(a)
    # How strongly can a naturally transmitted head direction be read later?
    for j, k in ((15, 9), (17, 1), (18, 11), (21, 12), (21, 13), (24, 6)):
        if j > i:
            continue
        l = m.model.layers[i]

        def normalize(z):
            return l.post_attention_layernorm(z.to(torch.bfloat16)).float()

        normalized = []
        for key in ELIG:
            resid = stored(key)[i]["mid"].float()
            write = -natural_write(m, j, k, "head", (key,))
            normalized.append(
                (normalize(resid + write) - normalize(resid - write)).mean(0)
            )
        yield f"head{j}_{k}", torch.stack(normalized).mean(0)
    # The direction of the last tag's unembedding in a frozen residual.
    w = m.lm_head.weight[151657].float() * m.model.norm.weight.float()
    factor = m.model.layers[i].post_attention_layernorm.weight.float()
    yield "tag", -w * factor


def panels(i):
    for name in ("xdev", "catalog-dev", "paraphrase", "available", "extra"):
        cs, buf = cached(name)
        target = torch.tensor([not bool(c.calls) for c in cs])
        allowed = buf["original"][:, 1].eq(151657)
        yield name, buf[str(i) + "_ln2"].float(), target, allowed, buf["original"][:, 0]
    for tag in ELIG_DEV + OTHER:
        x = inputs(i, "ln2", (tag,))[0]
        yield tag, x, torch.arange(len(x)) % 2 == 1, None, None


def auc(values, y):
    if not y.any() or y.all():
        return [None] * values.shape[1]
    d = values[y, None] - values[None, ~y]
    return (d.gt(0).float() + d.eq(0).float() * 0.5).mean((0, 1)).tolist()


def statistics(i, vectors):
    out = {k: {} for k in vectors}
    v = torch.stack(list(vectors.values())).T.contiguous()
    for panel, x, target, issued, margin in panels(i):
        a = x @ v
        measures = {"auc": auc(a, target)}
        if issued is not None:
            measures["issued_auc"] = auc(a[issued], target[issued])
            # Only comparisons with similar original margins. This avoids
            # rewarding a second read of the existing decision.
            if panel == "xdev":
                q = issued & target
                r = issued & ~target
                pairs = (margin[q, None] - margin[None, r]).abs() <= 1
                d = (a[q, None] - a[None, r])[pairs]
                measures["similar_auc"] = (
                    (d.gt(0).float() + 0.5 * d.eq(0)).mean(0).tolist()
                )
                measures["pairs"] = [int(pairs.sum())] * len(vectors)
                measures["errors"] = [int(pairs.any(1).sum())] * len(vectors)
                measures["wrong_mean"] = a[q].mean(0).tolist()
                measures["right_mean"] = a[r].mean(0).tolist()
        elif len(x) % 2 == 0:
            d = a[1::2] - a[::2]
            measures["paired"] = (
                (d.gt(0).float() + d.eq(0).float() * 0.5).mean(0).tolist()
            )
        for j, key in enumerate(out):
            out[key][panel] = {k: s[j] for k, s in measures.items()}
    return out


def report(m, i):
    d = dict(axes(m, i))
    spec = spectrum(i)
    y, n = pairs(i)
    anchors = outside(i)
    centers = [groupmean(y)]
    vectors = {}
    for mode in ("raw", "cut128", "cut512", "soft128", "soft512"):
        for suffix, extras in [("", []), ("_protected", anchors + centers)]:
            v = many(list(d.values()), extras, spec, mode)
            for kind, z in zip(d, v):
                vectors[f"{kind}_{mode}" + suffix] = z
    s = statistics(i, vectors)
    return dict(
        eigenvalues=spec[0][[0, 1, 7, 31, 127, 128, 511, 512, 1023, -1]].tolist(),
        results=s,
        norm={k: float(v.norm()) for k, v in vectors.items()},
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "--layers", nargs="+", type=int, default=[15, 16, 17, 18, 19, 21, 24, 27]
    )
    a = ap.parse_args()
    model = model_at()
    rows = {}
    for i in a.layers:
        r = report(model, i)
        rows[i] = r
        best = sorted(
            [
                (v["xdev"]["issued_auc"], k, v["xdev"]["auc"], v["xdev"]["similar_auc"])
                for k, v in r["results"].items()
            ],
            reverse=True,
        )
        print(
            i,
            [
                (k, round(all_, 3), round(n, 3), round(s, 3))
                for n, k, all_, s in best[:4]
            ],
            flush=True,
        )
        save(OUT / "metric-read.json", rows)
