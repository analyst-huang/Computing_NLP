"""Where is the predicate polarity present before the final comparison?

Only the prefix caches of original, hand-written, fully balanced cubes
are used. Rank on leave-one-form-out accuracy over construction services.
For each site report held-family AUC, paired sign, and attention mass at
the later decision. An attention mass is not a causal effect.
"""

from time import perf_counter
from .common import OUT, WORK, save, torch, model_at
from .cube_read import tags, labels
from .replay import Replay, alt_rows
from .directions import stored
from .routing import repeat_kv

POSITIONS = (
    "cue",
    "after",
    "user_last",
    "user_end",
    "new_line",
    "role",
    "call",
    "call_end",
    "result",
    "literal",
    "json_end",
    "turn_end",
    "new_role",
    "think",
)
D = len(POSITIONS)


def sites(p):
    x = p.inputs["input_ids"]
    j = torch.arange(x.size(1))
    k = torch.arange(len(x))
    a = p.changes
    b = (j * (x == 151657)).max(1).values
    c = (j * (x == 151658)).max(1).values
    e = (j * (x == 151665)).max(1).values
    assert (b > 0).all() and (b < c).all() and (c < e).all()
    assert (x[k, b - 5] == 151645).all()
    assert (x[k, b - 2] == 77091).all()
    assert (x[:, -10] == 151666).all()
    w = x.size(1)
    ix = torch.stack(
        [a, a + 1, b - 6, b - 5, b - 4, b - 2, b, c, e]
        + [torch.full_like(a, w - j) for j in (12, 11, 9, 5, 2)],
        1,
    )
    assert ix.shape == (p.n, D) and torch.equal(ix, alt_rows(ix))
    return ix


def extract(p):
    idx = sites(p)
    n = p.n
    s = stored(p.tag)
    outputs = []
    weights = []
    for layer, (k, v) in enumerate(p.kv):
        raw = v[torch.arange(n)[:, None], :, idx]
        assert raw.shape == (n, D, 8, 128)
        outputs.append(raw)
        keys = repeat_kv(torch.cat((k, s[layer]["k"][:, :, None]), 2), 2).float()
        q = s[layer]["q"].float()[:, :, None]
        raw = ((q @ keys.transpose(-1, -2)) * 128 ** (-0.5))[:, :, 0]
        mass = raw.masked_fill(
            ~p.inputs["attention_mask"].bool()[:, None], -torch.inf
        ).softmax(-1)
        take = mass[torch.arange(n)[:, None], :, idx]
        weights.append(take)
    return torch.stack(outputs, 2), torch.stack(weights, 2)


def coefficient(x):
    n = len(x)
    sign = labels(n)["P"]
    return (sign @ x.reshape(n, -1).float() / n).reshape(x.shape[1:])


def scores(x, axis):
    n = len(x)
    sign = labels(n)["P"]
    s = torch.einsum("bdihk,dihk->bdih", x.float(), axis)
    a = s[sign > 0]
    b = s[sign < 0]
    d = a[:, None] - b[None]
    z = (s - alt_rows(s)) * sign[:, None, None, None]
    return dict(
        auc=(d.gt(0).float() + 0.5 * d.eq(0)).mean((0, 1)),
        paired=(z.gt(0).float() + 0.5 * z.eq(0)).mean(0),
        gap=z.mean(0) / axis.norm(dim=-1).clamp_min(1e-8),
    )


def direction(m):
    centers = []
    for tag in tags("source"):
        p = Replay(m, tag)
        path = WORK / ("cue-" + tag + ".pt")
        if path.exists():
            data = torch.load(path, weights_only=True, mmap=True)
        else:
            h, mass = extract(p)
            data = dict(v=h, a=mass)
            torch.save(data, path)
        centers.append(coefficient(data["v"]))
    return torch.stack(centers)


def pooled(m):
    ref = direction(m)
    all_results = []
    for part in ("source", "dev"):
        summary = []
        for j, tag in enumerate(tags(part)):
            if part == "source":
                data = torch.load(
                    WORK / ("cue-" + tag + ".pt"), mmap=True, weights_only=True
                )
                vec, mass = data["v"], data["a"]
            else:
                p = Replay(m, tag)
                vec, mass = extract(p)
            x = scores(vec, (ref.sum(0) - ref[j]) / 3)
            y = scores(vec, ref[j])
            r = dict(
                **x, matched=y["auc"], mass=mass.float().mean(0).reshape(D, 28, 8, 2)
            )
            summary.append(r)
            print(
                tag,
                "best cross cue",
                [
                    (POSITIONS[k], round(float(x["auc"][k].max()), 3))
                    for k in [0, 2, 4, 6, 10, 12]
                ],
                flush=True,
            )
        all_results.append(
            {k: torch.stack([s[k] for s in summary]) for k in summary[0]}
        )
    return all_results


def collect(first, second):
    # Choose components entirely on construction cases. Keeping per-wording
    # minima in view exposes a cross-phrase sign reversal.
    d = first["auc"]
    index = 0.5 * d.mean(0) + 0.5 * d.amin(0)
    score = first["mass"].amax(-1).mean(0)
    accessed = (index - 0.5) * score.clamp_max(0.1).pow(0.25)
    result = {}

    def one(k, i, h):
        row = dict(site=POSITIONS[k], layer=i, kv=h, heads=[2 * h, 2 * h + 1])
        for tag, z in (("source", first), ("dev", second)):
            row[tag] = {name: v[:, k, i, h].tolist() for name, v in z.items()}
        return row

    for k, name in enumerate(POSITIONS):
        v = {}
        for tag, values in (("robust", index), ("attended", accessed)):
            top = values[k].flatten().argsort(descending=True)[:6].tolist()
            v[tag] = [one(k, r // 8, r % 8) for r in top]
        result[name] = v
    return result


if __name__ == "__main__":
    m = model_at()
    t = perf_counter()
    a, b = pooled(m)
    torch.save(dict(source=a, dev=b), WORK / "cue-all.pt")
    save(OUT / "cue-read.json", collect(a, b))
    print("time", round(perf_counter() - t, 2), flush=True)
