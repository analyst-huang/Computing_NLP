"""Compile two tests into one SwiGLU feature at the final block.

Use channel 102's natural down direction. The proposed channel adds to the
unmodified network, apart from removal of one low-norm original channel.
"""

from functools import lru_cache
import json
from .common import model_at, OUT, torch, save
from .directions import TIMING, DEVS, project, guard_means, inputs, backgrounds, stored
from .native import samples
from .weights import Piece
from .round3 import direction
from .screen import screen
import torch.nn.functional as F


def spare_unit(model):
    b = model.model.layers[27].mlp
    # Stable parameter-space choice independent of the measurement prompts.
    value = (
        b.gate_proj.weight.double().norm(dim=1)
        * b.up_proj.weight.double().norm(dim=1)
        * b.down_proj.weight.double().norm(dim=0)
    )
    return int(value.argmin())


def replace(model, j, g, u, d, label):
    b = model.model.layers[27].mlp
    one = torch.ones(1)
    changes = []
    for op, value in (("gate", g), ("up", u), ("down", d)):
        raw = getattr(b, op + "_proj").weight
        if op == "down":
            delta = value.float() - raw[:, j].float()
            changes.append(Piece(label + "_down", 27, op, delta, one, column=j))
        else:
            delta = value.float() - raw[j].float()
            changes.append(Piece(label + "_" + op, 27, op, one, delta, row=j))
    return changes


@lru_cache(maxsize=1)
def selectors():
    bg = backgrounds()
    x = bg[(27, "ln2")].float()
    close = torch.tensor([r[2] in ("more", "stop") for r in bg["info"]])
    guard = guard_means(27, "ln2")
    avg = [x[close].mean(0), x[~close].mean(0)]
    groups = samples(27, "ln2")
    nonend = [v.mean(0) for k, v in groups.items() if k != "end"]
    # No imposed Gaussian thresholds. Read a tag versus other role means.
    ends = [m.mean(0) for m in inputs(27, "ln2", TIMING + ("scope-source-0",))]
    mean = torch.stack(ends + avg[:1]).mean(0)
    t = project(
        mean,
        [m - mean for m in ends]
        + [avg[1], *nonend]
        + [m for m in guard if (F.cosine_similarity(m, mean, dim=0) < 0.8)],
    )
    # A constant-like reference at the same token definitions and background.
    means = [*ends, *avg, *nonend]
    center = torch.stack(means).mean(0)
    b = project(center, [v - center for v in means[:-1]])
    return t, b


def write_from(model, channel=102):
    rank = json.loads((OUT / "native-T.json").read_text())["rank"]
    desc = next(k for v in rank.values() for k in v if k["channel"] == channel)
    v = model.model.layers[27].mlp.down_proj.weight[:, channel].float()
    # Unit stop-logit shift with frozen scale at representative decisions.
    return v / desc["read"]


def cell(
    model,
    j,
    k,
    tag,
    offset,
    strength=24.0,
    threshold=0.4,
    channel=102,
    mode="dual",
    label="unit",
):
    v = write_from(model, channel)
    word = k if mode != "tag_only" else tag
    g = (word - threshold * offset) * (6 / (1 - threshold))
    if mode == "no_offset":
        g = word * 6
    u = tag if mode != "no_tag" else offset
    # The product is the specified shift when the two reads and offset equal one.
    # Balance new input and output norms by a power of two before BF16 rounding.
    down = v * (strength / float(F.silu(torch.tensor(6.0))))
    scale = 2 ** round(float(torch.log2(down.norm() / u.norm())) * 0.5)
    return replace(model, j, g, u * scale, down / scale, label)


def plans(m):
    out = {}
    j = spare_unit(m)
    tag, b = selectors()
    for r, p in [(-1, False), (128, False), (512, False), (512, True)]:
        k = direction("T", 27, "ln2", r, per_pair=p)
        for threshold in (0.2, 0.4):
            for strength in (24, 32):
                name = (
                    f"round4r{r}"
                    + ("p" if p else "")
                    + f"t{int(10*threshold)}s{strength}"
                )
                out[name] = cell(m, j, k, tag, b, strength, threshold, label=name)
    k = direction("T", 27, "ln2", -1)
    for mode in ("tag_only", "no_tag", "no_offset"):
        name = "round4_" + mode
        out[name] = cell(m, j, k, tag, b, mode=mode, label=name)
    name = "round4_mute"
    b0 = m.model.layers[27].mlp.down_proj.weight[:, j].float()
    out[name] = [Piece(name, 27, "down", -b0, torch.ones(1), column=j)]
    return out


def summary(m):
    j = spare_unit(m)
    t, b = selectors()
    k = direction("T", 27, "ln2", -1)
    axes = torch.stack([t, b, k]).T

    def scan(x):
        v = x.float() @ axes
        return dict(
            mean=v.mean(0).tolist(),
            std=v.std(0).tolist(),
            maximum=v.abs().amax(0).tolist(),
        )

    report = dict(
        channel=j,
        order=["tag", "reference", "dependency"],
        context={name: scan(vals) for name, vals in samples(27, "ln2").items()},
    )
    for label in DEVS:
        x = stored(label)[27]["ln2"]
        report[label] = [scan(x[j::2]) for j in (0, 1)]
    return report


if __name__ == "__main__":
    m = model_at()
    desc = summary(m)
    print("spare", desc["channel"], "end", desc["context"]["end"], flush=True)
    save(OUT / "round4-design.json", desc)
    screen(m, plans(m), DEVS[4:], "round4-screen-T")
