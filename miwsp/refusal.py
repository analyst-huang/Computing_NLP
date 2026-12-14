"""Compare native writers for a fixed negative tool-eligibility read.

Suppressing an opening delimiter can leave the probability of raw JSON high.
Compare head vectors, native MLP outputs, query pullbacks and the natural
aggregate contrast. A final control removes the component of the contrast
parallel to the start delimiter. Do not set a target refusal phrase.
"""

from functools import lru_cache
from collections import Counter
import json
from .common import model_at, OUT, WORK, save, torch
from .initial import ELIG, MORE, ELIG_DEV, OTHER
from .directions import natural_write, inputs, mean_difference
from .early import directions
from .bounded import apply
from .first_edit import write
from .lexical import recipe_at
from .screen import screen
from .stimuli import resources


@lru_cache(maxsize=4)
def options(m, i):
    tags = ELIG + MORE
    scale = write(m, i, "initial18").norm()

    def natural(j, k, mode):
        return -natural_write(m, j, k, mode, tags)

    def negative(j, k):
        return -mean_difference(torch.cat(inputs(j, k, tags)))

    def unit(x):
        return x / x.norm()

    result = dict(old=write(m, i, "initial18"), all=negative(i, "post"))
    for j, h in ((15, 9), (17, 1), (18, 11), (19, 3), (21, 12), (24, 6)):
        result[f"o{j}h{h}"] = natural(j, h, "head")
        if j > i:
            b = m.model.layers[j]
            a = natural(j, h, "ln1")
            w = b.self_attn.q_proj.weight[128 * h : 128 * (h + 1)].float()
            result[f"q{j}h{h}"] = (a @ w) * b.input_layernorm.weight.float()
    for j in (17, 18, 19, 21, 27):
        result[f"m{j}"] = negative(j, "mlp")
    residual = negative(27, "post")
    tag = unit(m.lm_head.weight[151657].float() * m.model.norm.weight.float())
    result["last"] = residual
    result["syntax"] = residual - (residual @ tag) * tag
    result["onlytag"] = -tag
    # Retain comparable geometric scale when mixing natural directions.
    result["pair"] = unit(result["o15h9"]) + unit(result["old"])
    result["plus"] = unit(result["old"]) + unit(result["all"])
    result["path"] = unit(result["o17h1"]) + unit(result["m18"])
    return {name: unit(v) * scale for name, v in result.items()}


def plans(m):
    k = "early15drec1t40"
    d = directions(m, 15)[k]
    table = {}
    for i, f in ((15, d), (19, recipe_at(19, "control", 512, "pca", 0.60, 1.5))):
        for code, v in options(m, i).items():
            for power in (2, 4, 6):
                name = f"reply{i}{code}x{power}"
                table[name] = apply(m, i, f, power * v, name)
    return table


def analyze(scope):
    tok, _ = resources()
    data = json.loads((WORK / f"{scope}-raw.json").read_text())
    out = {}
    for name in next(iter(data.values())):
        p = torch.tensor([r for s in data.values() for r in s[name]])
        q = torch.tensor([r for s in data.values() for r in s["base"]])
        truth = torch.arange(len(p)) % 2 == 0

        def adjusted(z):
            ids = z[:, 3].long()
            good = (ids == 151657) == truth
            like = torch.tensor(
                [tok.decode([w]).lstrip().startswith(("{", "[")) for w in ids.tolist()]
            )
            return good & ~like, like

        now, raw = adjusted(p)
        before, _ = adjusted(q)
        out[name] = dict(
            n=len(p),
            early_open=int(((p[:, 2] > 0) == truth).sum()),
            text_or_call=int(now.sum()),
            bare=int(raw.sum()),
            win=int((now & ~before).sum()),
            loss=int((before & ~now).sum()),
            vocabulary=Counter(str(int(r)) for r in p[~truth, 3].tolist()),
        )
    save(OUT / f"{scope}-choices.json", out)
    return out


if __name__ == "__main__":
    m = model_at()
    screen(m, plans(m), ELIG_DEV + OTHER, "reply-screen")
    for scope in (
        "clip-screen",
        "adapt-screen",
        "link-screen",
        "early-screen",
        "reply-screen",
    ):
        a = analyze(scope)
        for name, x in sorted(a.items(), key=lambda t: -t[1]["text_or_call"])[:4]:
            print(scope, name, x, flush=True)
