"""Which clause dominates when two permissions disagree?

Use the incoming 19.6 attention output, the downstream permissions read,
actual final logits and the delayed veto read of an installed rule. A 2x2
contrast per service/action pair distinguishes endpoint (permitted count)
from an OR decision and from reliance on the later clause.
"""

from collections import defaultdict
from functools import lru_cache
import json
from .common import OUT, torch, save, digest
from .consent_pair import location, stamp, inputs
from .follow_rule import vectors
from .veto_pair import denial
from .echo_read import reads
from .after_scope import design
from .echo_turn import BEGIN, END
from .antihead import state
import torch.nn.functional as F


@lru_cache(maxsize=8)
def stored(split, tag="base"):
    f = location(split, tag, "cuda")
    obj = json.loads((OUT / (f.stem + ".json")).read_text())
    d = torch.load(f, weights_only=True, mmap=True)
    assert digest(f) == obj["sha"] and obj["model"] == d["model"]
    assert obj["input_hash"] == d["sha"]
    return d


def crossed(v):
    q = v.view(-1, 4)
    a, b, c, d = q.T

    def summary(x):
        return dict(
            mean=float(x.mean()),
            sd=float(x.std(unbiased=False)),
            positive=int((x > 0).sum()),
            negative=int((x < 0).sum()),
        )

    return dict(
        n=len(q),
        means=q.mean(0).tolist(),
        disp=q.std(0).tolist(),
        earlier=summary((b - a + d - c) / 2),
        later=summary((c - a + d - b) / 2),
        first_only_vs_second_only=summary(b - c),
        interaction=summary(d + a - b - c),
        both_single_above_denied=int(((b > a) & (c > a)).sum()),
    )


def values(d):
    x = d["x27"].float()
    g, t, b = design()["nextlongap"]
    v = denial("guarded")
    _, p, u, _ = reads(kind="null")

    def amplitude(g, delta, scale):
        return (F.silu(g + delta) - F.silu(g - delta)) * scale / 8

    z = x[:, 0]
    y = x[:, 1]
    drive = amplitude(z @ g, z @ (4 * t), z @ b)
    stop = amplitude(60 * (y @ (v + p - 1.3 * u)), y @ (4 * u), y @ p)
    output = dict(
        start=d["start"][:, 0],
        begins=(d["start"][:, 1] == BEGIN).float(),
        end=d["end"][:, 0],
        ends=(d["end"][:, 1] == END).float(),
        drive=drive,
        stop=stop,
        veto=y @ v,
        start_veto=z @ v,
        active=(drive > 0.5).float(),
        stops=(stop > 0.5).float(),
    )
    for l in (17, 19, 23, 27):
        r = vectors(l, "strict", "raw")[0]
        for i in (0, 1):
            output[f"read{l}_{i}"] = d[f"x{l}"][:, i].float() @ r
    for l, h in d["heads"]:
        for t, s in enumerate(state("source", l, h)):
            a = (s[::2] - s[1::2]).mean(0)
            u = a / (a @ a)
            output[f"head{l}_{h}_{t}"] = (d[f"h{l}_{h}"][:, t].float() - s.mean(0)) @ u
    return output


def analyze(split, tag):
    d = stored(split, tag)
    assert stamp(inputs(split)) == d["sha"]
    v = values(d)
    if split != "veto":
        out = {k: crossed(z) for k, z in v.items()}
    else:
        out = defaultdict(dict)
        groups = [x["group"] for x in d["meta"]]
        for k, z in v.items():
            for g in sorted(set(groups)):
                y = z[[q == g for q in groups]]
                out[k][g] = dict(
                    n=len(y),
                    mean=float(y.mean()),
                    sd=float(y.std()),
                    positive=int((y > 0.5).sum()),
                )
    result = dict(
        model=d["model"],
        input_hash=d["sha"],
        measurements=out,
        values={k: v.tolist() for k, v in v.items()},
    )
    save(OUT / f"consent-axes-{split}-{tag}.json", result)
    print(split, tag, len(d["meta"]), flush=True)


if __name__ == "__main__":
    torch.set_num_threads(4)
    assert not (OUT / "LOCK.json").exists()
    for tag in ("base", "stage-both36"):
        for split in ("source", "dev", "veto"):
            if split != "source" or tag == "base":
                analyze(split, tag)
