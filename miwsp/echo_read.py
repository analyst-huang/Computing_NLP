"""Recover a delayed effect of the initial comparison through a causal contrast.

A and P have the same recipient prompt and continuation. Their only
difference is the installed incremental output of layer 17's MLP at the
tool-decision token. A has its own increment, P has its polarity partner's.
Measure how much can be read downstream at the sentence boundary.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import WORK, OUT, save, torch
from .echo_probe import TAG
from .geometry import conditional, spectrum
from .directions import guard_means, inputs, COND, TIMING
from .native import samples
from .field_control import SOURCE as FIELD

L = 27


@lru_cache(maxsize=12)
def data(split, style):
    items = [
        torch.load(WORK / f"echo-{TAG}-{split}-{style}-{i}.pt", weights_only=True)
        for i in range(4)
    ]
    return {k: torch.cat([z[k] for z in items]) for k in items[0]}


def mean(a):
    return torch.stack(a).mean(0)


def half(x):
    # Positive for keep-quiet requests.
    return (x[1::2] - x[::2]).mean(0) * 0.5


@lru_cache(maxsize=1)
def background():
    keep = list(guard_means(L, "ln2"))
    keep.extend(x.mean(0) for x in samples(L, "ln2").values())
    for x in inputs(L, "ln2", (*COND, *TIMING, *FIELD)):
        keep.extend(x[k::2].mean(0) for k in (0, 1))
    return keep


@lru_cache(maxsize=24)
def reads(styles=(0, 1, 2, 3), kind="swap", mode="soft512"):
    zeros = list(background())
    points = []
    moves = []
    original = []
    plain = []
    mixed = []
    norm = []
    for j in styles:
        s = data("source", j)
        y = s["all_read"].float()
        zeros.extend(y[k::2, 0].mean(0) for k in (0, 1))
        zeros.extend(s["base_read"][k::2, 0].float().mean(0) for k in (0, 1))
        norm.append(s["all_res"].float().square().mean(1).sqrt())
        a = y[:, 1]
        p = s["partner_read"][:, 1].float()
        base = s["remove_read"][:, 1].float()
        plain.extend(v.mean(0) for v in base.chunk(4))
        for t, q, b in zip(a.chunk(4), p.chunk(4), base.chunk(4)):
            points.append(t.mean(0))
            original.append(half(b))
            mixed.append(half(t))
            if kind in ("swap", "shield", "null", "center"):
                moves.append(half(t - q) * 0.5)
            elif kind == "remove":
                moves.append(half(t - b))
            elif kind == "before":
                moves.append(half(b))
            elif kind == "observed":
                moves.append(half(t))
            else:
                raise ValueError(kind)
    d = mean(moves)
    v = mean(points)
    nuisance = [q - v for q in points[:-1]]
    spectrum_ = spectrum(L)
    extra = original if kind == "shield" else []
    if kind in ("null", "center"):
        extra += plain
    if kind == "null":
        extra += original
    r = conditional(d, zeros + nuisance + [v] + extra, spectrum_, mode)
    t = conditional(v, zeros + nuisance + mixed, spectrum_, mode)
    c = mean(zeros + points)
    u = conditional(c, [q - c for q in (zeros + points)[:-1]] + mixed, spectrum_, mode)
    assert abs(float(d @ r) - 1) < 1e-3
    assert (torch.stack(zeros + points) @ u - 1).abs().max() < 1e-3
    assert (torch.stack(zeros) @ torch.stack([r, t]).T).abs().max() < 1e-3
    return r, t, u, float(torch.cat(norm).median())


def stats(v):
    return dict(
        n=len(v),
        mu=float(v.mean()),
        sd=float(v.std()),
        rms=float(v.square().mean().sqrt()),
        peak=float(v.abs().max()),
        q=[float(a) for a in torch.quantile(v, torch.tensor([0.1, 0.5, 0.9]))],
    )


def test(v, paired=False):
    out = dict(contrast=stats(v[:, 0]), locus=stats(v[:, 1]), bias=stats(v[:, 2]))
    if paired:
        r = v[:, 0]
        out.update(
            pair=int((r[1::2] > r[::2]).sum()),
            yes=stats(r[::2]),
            no=stats(r[1::2]),
            neg_hit=int((r[1::2] > 0.5).sum()),
            false=int((r[::2] > 0.5).sum()),
        )
    return out


def scope():
    for kind in ("swap", "remove", "observed", "before", "shield", "center", "null"):
        for mode in ("soft512", "soft128", "raw"):
            yield kind, mode


def report(styles, panels):
    d = {}
    for kind, mode in scope():
        r, t, u, rms = reads(styles, kind, mode)
        b = torch.stack([r, t, u], 1)
        cells = {}
        for key, z in samples(L, "ln2").items():
            cells[key] = test(z @ b)
        for split, j in panels:
            e = data(split, j)
            for k in ("all", "partner", "remove", "base"):
                cells[f"{split}{j}_{k}"] = test(e[k + "_read"][:, 1].float() @ b, True)
            cells[f"{split}{j}_first"] = test(e["all_read"][:, 0].float() @ b, True)
        d[kind + "_" + mode] = dict(rms=rms, norm=b.norm(dim=0).tolist(), read=cells)
        s = cells["plain_reply"]["contrast"]
        print(
            kind,
            mode,
            round(s["rms"], 2),
            round(s["peak"], 2),
            [
                (k, x["neg_hit"], x["false"], x["pair"], round(x["no"]["mu"], 2))
                for k, x in cells.items()
                if k.endswith("_all")
            ],
            flush=True,
        )
    return d


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--source", type=int, nargs="+", default=[0, 1, 2, 3])
    ap.add_argument("--dev", type=int, nargs="*", default=[])
    a = ap.parse_args()
    panels = [("source", k) for k in a.source] + [("dev", k) for k in a.dev]
    z = report(tuple(a.source), panels)
    save(
        OUT
        / (
            "echo-axes-"
            + "".join(map(str, a.source))
            + "-"
            + "".join(map(str, a.dev))
            + ".json"
        ),
        z,
    )
