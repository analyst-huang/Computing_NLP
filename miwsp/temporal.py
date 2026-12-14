"""Counterfactual transfer from individual prefix regions to the last position.

Only stored prefix keys and values change. The final position visits every
layer again, keeping its newly computed query, current key and current value.
A swap of every changed prefix row must give the full partner distribution.
"""

import time
from argparse import ArgumentParser
from .common import torch, OUT, model_at, save
from .replay import Replay, alt_rows
from .scan import contrast
import torch.nn.functional as F


def windows(p):
    ids = p.inputs["input_ids"]
    pos = torch.arange(ids.shape[1])[None, :]
    width = ids.shape[1]
    assert torch.equal(alt_rows(p.changes), p.changes)
    assert torch.equal(p.inputs["attention_mask"], alt_rows(p.inputs["attention_mask"]))
    assert (
        ids[:, -9:]
        == torch.tensor([151645, 198, 151644, 77091, 198, 151667, 271, 151668, 271])
    ).all()
    assert (p.changes < width - 9).all()
    masks = {
        "word": pos == p.changes[:, None],
        "rest": (pos > p.changes[:, None]) & (pos < width - 9),
        "end": (pos == width - 9).expand(p.n, -1),
        "role": ((pos >= width - 8) & (pos < width - 4)).expand(p.n, -1),
        "think": ((pos >= width - 4) & (pos < width - 1)).expand(p.n, -1),
    }
    all_prefix = (pos >= p.changes[:, None]) & (pos < width - 1)
    assert torch.equal(sum(masks.values()), all_prefix.long())
    masks["all"] = all_prefix
    masks["content"] = masks["word"] | masks["rest"]
    masks["after_content"] = all_prefix & ~masks["content"]
    return masks


class Path:
    def __init__(self, p, design):
        self.p = p
        self.design = design
        self.region = windows(p)
        self.which = {k: m.nonzero(as_tuple=True) for k, m in self.region.items()}

    def __call__(self, i, k, x):
        return x

    def attention(self, i, arm, q, k, v, mask, scale):
        window, levels, part = self.design[arm]
        if i in levels and part:
            a, b = self.which[window]
            if "k" in part:
                k[a, :, b] = k[a ^ 1, :, b]
            if "v" in part:
                v[a, :, b] = v[a ^ 1, :, b]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        if i in levels and part:
            if "k" in part:
                k[a, :, b] = k[a ^ 1, :, b]
            if "v" in part:
                v[a, :, b] = v[a ^ 1, :, b]
        return y


def plans(p):
    all_layers = tuple(range(28))
    areas = windows(p)
    design = {"original": ("all", (), ""), "partner": ("all", all_layers, "kv")}
    for region in areas:
        if region != "all":
            design[region] = (region, all_layers, "kv")
        for part in ("k", "v"):
            design[region + "_" + part] = (region, all_layers, part)
    for a, b in ((0, 7), (7, 13), (13, 17), (17, 21), (21, 24), (24, 28)):
        group = tuple(range(a, b))
        outside = tuple(i for i in all_layers if i not in group)
        for region in ("word", "rest", "all"):
            design[f"{a}.{b}only_{region}"] = (region, group, "kv")
        design[f"{a}.{b}except"] = ("all", outside, "kv")
    for i in (7, 13, 17, 21, 24):
        design[f"before{i}"] = ("all", tuple(range(i)), "kv")
        design[f"from{i}"] = ("all", tuple(range(i, 28)), "kv")
    design["recheck"] = ("all", (), "")
    return design


@torch.inference_mode()
def trace(m, tag):
    p = Replay(m, tag)
    design = plans(p)
    start = time.perf_counter()
    path = Path(p, list(design.values()))
    z = p.run(path, count=len(design))
    assert torch.equal(z[0], p.reference) and torch.equal(z[-1], p.reference)
    assert torch.equal(z[1], alt_rows(p.reference))
    scores = p.stats(z)
    data = {k: contrast(p, v, p.original, "swap") for k, v in zip(design, scores)}
    out = dict(
        tag=tag,
        n=len(p.cases),
        self_bitwise=True,
        other_bitwise=True,
        lengths={
            k: [int(v.sum(1).min()), int(v.sum(1).max())]
            for k, v in path.region.items()
        },
        arms=data,
    )
    save(OUT / f"when-{tag}.json", out)
    print(
        tag,
        round(time.perf_counter() - start, 1),
        [
            (k, round(data[k]["fixed"][0], 2))
            for k in (
                "partner",
                "word",
                "rest",
                "end",
                "role",
                "think",
                "before13",
                "from13",
            )
        ],
        flush=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    m = model_at()
    for tag in args.tags:
        trace(m, tag)
