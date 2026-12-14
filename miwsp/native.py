"""Measure existing gate specificity for closing and post-result decisions."""

from functools import lru_cache
import json
from .directions import COND, TIMING, inputs, backgrounds, select_site, stored
from .common import model_at, OUT, WORK, save, torch


@lru_cache(maxsize=1)
def extra():
    return torch.load(WORK / "background.pt", weights_only=True, mmap=True)


@lru_cache(maxsize=1)
def middle():
    return torch.load(WORK / "middle.pt", weights_only=True, mmap=True)


def samples(i, site, heads=None):
    if (i, site) == (17, "ln1"):
        z = torch.load(WORK / "bridge-background.pt", weights_only=True, mmap=True)
    else:
        z = extra()
    if (i, site) not in z:
        z = middle()
    groups = {}
    for kind in ("plain_reply", "plain_prompt", "tool_prompt", "tool_reply"):
        keep = torch.tensor([label == kind for label in z["kind"]])
        groups[kind] = select_site(z[(i, site)][keep], heads)
    other = backgrounds()
    for kind in ("pre", "call", "end"):
        keep = torch.tensor(
            [
                (
                    "end"
                    if cls in ("more", "stop")
                    else "pre" if cls in ("start", "abstain") else "call"
                )
                == kind
                for _, _, cls, pos in other["info"]
            ]
        )
        groups[kind] = select_site(other[(i, site)][keep], heads)
    return groups


def moments(x):
    t = x.float()
    return dict(
        n=len(t),
        rms=t.square().mean(0).sqrt(),
        mean=t.mean(0),
        absolute=t.abs().mean(0),
        maximum=t.abs().amax(0),
        minimum=t.amin(0),
        positive=t.gt(1).float().mean(0),
    )


@torch.inference_mode()
def response(model, i, task):
    layer = model.model.layers[i]
    op = layer.mlp
    z = {
        key: moments(op.act_fn(op.gate_proj(x.bfloat16())))
        for key, x in samples(i, "ln2").items()
    }
    tags = COND if task == "C" else TIMING
    z["positive"] = moments(
        op.act_fn(torch.cat(inputs(i, "gate", tags))[::2].bfloat16())
    )
    z["negative"] = moments(
        op.act_fn(torch.cat(inputs(i, "gate", tags))[1::2].bfloat16())
    )
    # Estimate signed *direct* read, suppressing the changes to other blocks.
    # At the final layer it is a contribution on a fixed RMS denominator.
    u = model.lm_head.weight
    f = model.model.norm
    assert i == 27
    weight = []
    for label in tags:
        base = stored(label)[i]["post"][::2].float()
        ids = json.loads((OUT / f"replay-{label}.json").read_text())
        y = 151657 if task == "C" else 151645
        foil = torch.tensor(ids["foil"][::2])
        rms = (base.square().mean(-1) + f.variance_epsilon).sqrt()
        weight.append(
            (u[y].float() - u[foil].float()) * f.weight.float()[None] / rms[:, None]
        )
    read = torch.cat(weight).mean(0) @ op.down_proj.weight.float()
    a = z["positive"]["mean"]
    b = z["negative"]["mean"]
    other = ("pre",) if task == "T" else ("end",)
    refs = ["plain_reply", "plain_prompt", "tool_prompt", "tool_reply", "call", *other]
    nuisance = torch.stack([z[k]["rms"] for k in refs]).square().mean(0).sqrt()
    signed = a * read
    response = a.abs() / (nuisance + 0.1)
    score = signed.abs() * response
    ids = score.argsort(descending=True)
    by_name = {}
    for metric, values in [
        ("response", response),
        ("strength", signed.abs()),
        ("both", score),
    ]:
        order = values.argsort(descending=True)
        r = []
        for j in order[:64]:
            r.append(
                dict(
                    channel=int(j),
                    direct=float(signed[j]),
                    specificity=float(response[j]),
                    nuisance=float(nuisance[j]),
                    pos=float(a[j]),
                    neg=float(b[j]),
                    read=float(read[j]),
                    gates={
                        k: {
                            name: float(stat[j])
                            for name, stat in v.items()
                            if name != "n"
                        }
                        for k, v in z.items()
                    },
                )
            )
        by_name[metric] = r
        print(
            task,
            metric,
            [
                (row["channel"], round(row["direct"], 3), round(row["specificity"], 1))
                for row in r[:8]
            ],
            flush=True,
        )
    save(OUT / f"native-{task}.json", dict(layer=i, task=task, rank=by_name))
    return by_name


if __name__ == "__main__":
    m = model_at()
    for task in ("C", "T"):
        response(m, 27, task)
