"""Does an equality direction from a post-tool result travel to the initial turn?

Check whether early equality contrasts travel across different arguments
to a comparison. Only measurement here. No weights depend on this script.
"""

from .common import torch, OUT, save
from .logic import ALL, POLARITY, stats
from .product import two_axes
from .directions import mean_difference, inputs

ELIG = ("fit-source-0", "fit-source-1")
ELIG_DEV = tuple(k.replace("source", "dev") for k in ELIG)


def analyze(layer):
    a = inputs(layer, "ln2", ALL)
    f = inputs(layer, "ln2", ELIG)
    test = inputs(layer, "ln2", ELIG_DEV)
    groups = {name: mean_difference(v) for name, v in zip(ELIG, f)}
    d = torch.stack([mean_difference(t) for t in a])
    polarity = torch.tensor(POLARITY)[:, None]
    groups["eq"] = (d * polarity).mean(0)
    groups["act"] = d.mean(0)
    if layer in (15, 16, 17, 18, 19, 21, 24, 27):
        e, p = two_axes(layer, 512, "both")
        groups["p_eq"] = e
        groups["p_polarity"] = p
    center = torch.stack([t.mean(0) for t in f]).mean(0)
    report = {}
    for name, k in groups.items():
        k = k / k.norm().clamp_min(1e-10)
        report[name] = {tag: stats((x - center) @ k) for tag, x in zip(ELIG_DEV, test)}
    return report


if __name__ == "__main__":
    torch.set_num_threads(3)
    data = {}
    for i in range(28):
        data[i] = analyze(i)
        print(
            i,
            {
                name: [round(v["paired"], 2) for v in t.values()]
                for name, t in data[i].items()
            },
            flush=True,
        )
    save(OUT / "transfer-initial.json", data)
