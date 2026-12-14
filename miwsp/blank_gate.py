"""Personal-list test of the decision between a filled and an empty object.

Per-service mean protections for the start of the argument map, critical
cases with one mandatory field and unrelated token roles. Never estimate
directions from natural xLAM prompts or queries outside the construction
split. All cell indices zero based.
"""

from functools import lru_cache
from collections import defaultdict
import json
from .blank import path, EMPTY, FULL, SITES
from .common import OUT, torch, save, digest
from .geometry import conditional, spectrum
from .directions import backgrounds, COND, TIMING, inputs
from .native import samples
from .echo_read import mean
from .round8 import set_cell
from .follow_rule import signed_auc

CELLS = [5791, 3194]


@lru_cache(maxsize=2)
def observed(split):
    f = path(split, "cpu")
    hdr = json.loads((OUT / f"blank-cpu-{split}.json").read_text())
    assert hdr.pop("sha256") == digest(f)
    z = torch.load(f, weights_only=True)
    assert z["meta"] == hdr
    assert z["empty"].reshape(-1, 10).eq(torch.tensor([1, 0] * 4 + [0, 0])).all()
    return z


@lru_cache(maxsize=6)
def protected(i):
    d = backgrounds()
    clusters = defaultdict(list)
    for (uid, group, kind, t), x in zip(d["info"], d[i, "ln2"], strict=True):
        clusters[kind, group if kind in ("start", "abstain") else ""].append(x.float())
    values = [mean(xs) for (kind, name), xs in clusters.items() if kind != "empty"]
    for v in samples(i, "ln2").values():
        values.append(v.float().mean(0))
    for x in inputs(i, "ln2", (*COND, *TIMING)):
        values.extend(x[k::2].mean(0) for k in (0, 1))
    need = torch.stack(
        [q for (k, g), v in clusters.items() if k == "nonempty" for q in v]
    )
    return values, need


@lru_cache(maxsize=48)
def reads(i, domain, mode):
    x = observed("source")["x" + str(i)].float().view(12, 2, 10, 2048)
    zeros, required = protected(i)
    spec = spectrum(i)

    def bank(t, avg):
        arr = t.mean(avg)
        return list(arr.reshape(-1, 2048))

    styles = [0, 2, 4, 6]
    if domain == "noask":
        styles = styles[2:]
    if domain == "words":
        styles = styles[:2]
    if domain == "simple":
        styles = styles[2:3]
    group = (0, 1) if domain != "number" else (0,)
    yes = bank(x[:, :, styles], group)
    no = bank(x[:, :, [q + 1 for q in styles] + [8, 9]], group)
    off = list(zeros)
    if domain == "id":
        no += bank(x[:, :, [8, 9]], (1,))
        no += list(required[::4])
    if domain == "object":
        yes += bank(x[:, :, styles], (1, 2))
        no += bank(x[:, :, [q + 1 for q in styles]], (1, 2))

    def axis(v, a):
        p = mean(v)
        u = conditional(p, a + [y - p for y in v[:-1]], spec, mode)
        assert (torch.stack(v) @ u - 1).abs().max() < 0.001
        assert not a or (torch.stack(a) @ u).abs().max() < 0.001
        return u

    # t belongs to optional-object argument starts in either state.
    # b is a common offset, enforced on all listed positions.
    r = axis(yes, no + off)
    t = axis(yes + no, off)
    b = axis(yes + no + off, [])
    required_only = bank(x[:, :, [8, 9]], (0, 1))
    a = axis(bank(x[:, :, :8], (0, 1)), required_only + off)
    return r, t, b, a


@lru_cache(maxsize=1)
def dirs(m):
    g = m.model.norm.weight.double()
    w = m.lm_head.weight
    x = w[EMPTY].double() * g
    y = w[FULL].double() * g
    z = x - y
    # Alternative removes the component raising/lowering the most common
    # competing syntax. Fix unit effect on EMPTY vs FULL in both cases.
    keep = x - (x @ y) * y / (y @ y)
    r = observed("source")
    rms = (r["mid27"] + r["out"]).float().square().mean(1).sqrt().median()
    return dict(
        symmetric=(z / (z @ z)).float(), direct=(keep / (z @ keep)).float()
    ), float(rms)


@lru_cache(maxsize=1)
def plans(m):
    vec, rms = dirs(m)
    out = {}
    for domain in ("all", "number", "id", "object", "simple", "words", "noask"):
        for mode in ("soft512", "raw"):
            r, t, b, a = reads(27, domain, mode)
            for suffix, margin, prior, optional, gain, k in [
                ("a", 0.5, 1.0, 0.0, 8.0, "symmetric"),
                ("b", 0.5, 1.0, 0.0, 14.0, "symmetric"),
                ("c", 0.5, 1.0, 0.0, 22.0, "symmetric"),
                ("d", 0.35, 1.0, 0.0, 14.0, "symmetric"),
                ("e", 0.65, 1.0, 0.0, 14.0, "symmetric"),
                ("f", 0.5, 0.25, 0.0, 14.0, "symmetric"),
                ("g", 0.35, 1.0, 1.0, 14.0, "symmetric"),
                ("h", 0.25, 0.5, 1.0, 14.0, "symmetric"),
                ("j", 0.5, 0.5, 0.5, 14.0, "symmetric"),
                ("k", 0.5, 1.0, 0.0, 14.0, "direct"),
                ("m", 0.35, 1.0, 1.0, 22.0, "direct"),
                ("n", 0.5, 1.0, 0.0, -14.0, "symmetric"),
                ("p", 0.5, 0.5, 0.5, 22.0, "direct"),
                ("q", 0.5, 0.5, 0.5, 32.0, "direct"),
                ("r", 0.6, 0.5, 0.5, 24.0, "direct"),
                ("s", 0.5, 0.5, 0.5, 22.0, "symmetric"),
                ("t", 0.5, 0.5, 0.5, 32.0, "symmetric"),
                ("u", 0.6, 0.5, 0.5, 24.0, "symmetric"),
                ("v", 0.6, 0.5, 0.5, 32.0, "direct"),
                ("w", 0.55, 0.75, 0.75, 24.0, "direct"),
            ]:
                code = "blank" + domain + mode + suffix
                v = vec[k] * (rms * gain / 8)
                f = 2 ** round(0.5 * float(torch.log2(v.norm() / t.norm())))
                gate = 36 * (r - margin * b + prior * (t - b) + optional * (a - t))
                ops = []
                for sign, j in zip((1.0, -1.0), CELLS):
                    ops += set_cell(
                        m,
                        27,
                        j,
                        gate + 4 * sign * t,
                        t * f,
                        sign * v / f,
                        code + str(j),
                    )
                out[code] = ops
    return out


def compare(gold, a, y):
    win = torch.where(gold, EMPTY, FULL)
    correct = y[:, 1] == win
    old = a[:, 1] == win
    return dict(
        n=len(y),
        ok=int(correct.sum()),
        was=int(old.sum()),
        recovered=int((correct & ~old).sum()),
        damaged=int((~correct & old).sum()),
        empty=int((y[:, 1] == EMPTY).sum()),
        other=int(((y[:, 1] != EMPTY) & (y[:, 1] != FULL)).sum()),
        gap=float(y[:, 0].mean()),
        effect=float((y[:, 0] - a[:, 0]).mean()),
    )


def probe(split):
    x = observed(split)
    out = {}
    for i in SITES:
        v = x["x" + str(i)].float()
        vals = {}
        for tag in ("raw", "soft512"):
            r, t, b, a = reads(i, "all", tag)
            if i != 27 and tag != "raw":
                continue
            s = v @ r
            y = x["empty"]
            kinds = x["meta"]["labels"]
            hist = {}
            for g in dict.fromkeys(kinds):
                cm = torch.tensor([h == g for h in kinds])
                h = v[cm] @ torch.stack([r, t, b, a]).T
                z = x["decision"][cm, 1]
                hist[g] = dict(
                    n=len(h),
                    empty=int((z == EMPTY).sum()),
                    full=int((z == FULL).sum()),
                    scores=h.mean(0).tolist(),
                    sd=h.std(0).tolist(),
                )
            calls = v @ t
            item = dict(
                auc=signed_auc(s[y], s[~y]),
                pass_empty=int((s[y] > 0.5).sum()),
                flag_full=int((s[~y] > 0.5).sum()),
                slope=float(calls.mean()),
                n=len(s),
                stats=hist,
                required=int((protected(i)[1] @ r > 0.5).sum()),
                n_required=len(protected(i)[1]),
            )
            vals[tag] = item
        out[i] = vals
    return out


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    torch.set_num_threads(5)
    for split in ("source", "dev"):
        report = probe(split)
        print(
            split,
            [
                (
                    k,
                    round(x["raw"]["auc"], 3),
                    x["raw"]["pass_empty"],
                    x["raw"]["flag_full"],
                )
                for k, x in report.items()
            ],
        )
        save(OUT / f"blank-probe-{split}.json", report)
