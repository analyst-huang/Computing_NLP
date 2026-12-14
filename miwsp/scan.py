"""Bidirectional interchange at the last position. No generator hooks."""

import time
from argparse import ArgumentParser
from .common import model_at, ROOT, WORK, OUT, save, torch
from .replay import Replay, alt_rows
from wsp.edits import variant
from wsp.checkpoint import read_patch


def states(tag):
    return torch.load(WORK / "states" / (tag + ".pt"), weights_only=True, mmap=True)


def cell_edit(model):
    ops, fac = read_patch(ROOT / "wsp/release/primary")
    return variant(model, [s for s in ops if s["op"] == "replace"], fac)


def pairs(x):
    return x[::2], x[1::2]


def readout(x, v):
    """Read a held-family signal along an unfit construction contrast."""
    a, b = pairs(x.float())
    direction = (a - b).mean(0)
    direction = direction / direction.norm().clamp_min(1e-12)
    s = v.float() @ direction
    c, d = pairs(s)
    y = c - d
    diff = c[:, None] - d[None]
    return dict(
        mean=float(y.mean()),
        median=float(y.median()),
        direction_norm=float((a - b).mean(0).norm()),
        paired=float(((y > 0).float() + 0.5 * (y == 0)).mean()),
        auc=float(((diff > 0).float() + 0.5 * (diff == 0)).mean()),
    )


def features(source, dev):
    s, v = states(source), states(dev)
    report = {}
    for i in range(28):
        layer = {}
        for site in (
            "pre",
            "ln1",
            "att",
            "mid",
            "ln2",
            "gate",
            "up",
            "z",
            "mlp",
            "post",
        ):
            layer[site] = readout(s[i][site], v[i][site])
        for h in range(16):
            for loc in ("head", "q"):
                layer[loc + str(h)] = readout(s[i][loc][:, h], v[i][loc][:, h])
        report[i] = layer
    save(OUT / f"read-{source}.json", dict(source=source, dev=dev, layers=report))
    return report


class Single:
    """Do one intervention per arm. A self arm checks the entire computation."""

    def __init__(self, layer, donor):
        self.layer, self.d = layer, donor[layer]
        self.arms = ["self", "att", "mlp", "post"] + [f"head{h}" for h in range(16)]

    def __call__(self, i, site, t):
        if i != self.layer:
            return t
        if site == "head":
            ix = torch.arange(16, device=t.device)
            t[ix + 4, :, ix, :] = self.d[site].transpose(0, 1)
        elif site in ("att", "mlp", "post"):
            t[self.arms.index(site)] = self.d[site]
        return t


def contrast(replay, value, baseline, mode):
    diff = value - baseline
    pos, neg = (
        (1.0, 1.0)
        if mode == "rescue"
        else (-1.0, -1.0) if mode == "clamp" else (-1.0, 1.0)
    )
    a, b = pairs(diff)
    out = {}
    for j, metric in enumerate(("fixed", "dynamic", "hits")):
        y = torch.cat((a[:, j] * pos, b[:, j] * neg))
        out[metric] = [
            float(y.mean()),
            float((a[:, j] * pos).mean()),
            float((b[:, j] * neg).mean()),
        ]
    out["switched"] = int((value[:, 2] != baseline[:, 2]).sum())
    out["favor"] = [int(value[::2, 2].sum()), int(value[1::2, 2].sum())]
    return out


@torch.inference_mode()
def scan(model, tag, mode="swap", start=0):
    p = Replay(model, tag)
    ref, logit = p.capture()
    assert p.check(logit[None])["differ"] == 0
    baseline = p.original
    if mode == "swap":
        donor = {i: {k: alt_rows(v) for k, v in a.items()} for i, a in ref.items()}
        return measure(p, mode, ref, baseline, donor, alt_rows(baseline), start)
    with cell_edit(model):
        other, z = p.capture()
        after = p.stats(z[None])[0]
        if mode == "clamp":
            return measure(p, mode, other, after, ref, baseline, max(start, 17))
    assert mode == "rescue"
    return measure(p, mode, ref, baseline, other, after, max(start, 17))


@torch.inference_mode()
def measure(p, mode, ref, baseline, donor, comparison, start):
    report = dict(
        mode=mode,
        tag=p.tag,
        n=p.n,
        first_layer=start,
        metrics=[
            "target-fixed",
            "target-best_other",
            "target_won",
            "argmax",
            "target",
            "max",
        ],
        baseline=baseline.tolist(),
        donor=comparison.tolist(),
        layers={},
    )
    raw = {}
    dest = OUT / f"scan-{p.tag}-{mode}.json"
    t0 = time.perf_counter()
    for i in range(27, start - 1, -1):
        swap = Single(i, donor)
        x = ref[i]["pre"][None].expand(len(swap.arms), -1, -1)
        z = p.run(swap, i, x)
        assert torch.equal(p.stats(z[:1])[0], baseline), (i, p.tag, mode)
        trial = p.stats(z)
        del z
        byarm = {
            name: contrast(p, v, baseline, mode) for name, v in zip(swap.arms, trial)
        }
        report["layers"][i] = byarm
        raw[i] = {name: v.tolist() for name, v in zip(swap.arms, trial)}
        important = sorted(
            (
                (abs(a["fixed"][0]), name, a)
                for name, a in byarm.items()
                if name.startswith("head")
            ),
            reverse=True,
        )[:2]
        print(
            p.tag,
            mode,
            i,
            "elapsed",
            round(time.perf_counter() - t0, 1),
            "best",
            [(s, round(a["fixed"][0], 2), a["switched"]) for _, s, a in important],
            "mlp",
            round(byarm["mlp"]["fixed"][0], 2),
            "att",
            round(byarm["att"]["fixed"][0], 2),
            "post",
            round(byarm["post"]["fixed"][0], 2),
            flush=True,
        )
        save(dest, report)
    save(WORK / f"obs-{p.tag}-{mode}.json", raw)
    return report


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    ap.add_argument(
        "--mode", default="swap", choices=("rescue", "clamp", "swap", "read")
    )
    ap.add_argument("--begin", type=int, default=0)
    args = ap.parse_args()
    m = None if args.mode == "read" else model_at()
    for tag in args.tags:
        if args.mode == "read":
            features(tag, tag.replace("-source-", "-dev-"))
        else:
            scan(m, tag, args.mode, args.begin)
