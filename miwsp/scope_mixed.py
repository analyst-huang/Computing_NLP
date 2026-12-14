"""Can a second permission protect a valid later action?

Keep all existing low-activity cells. Replace only the authorization
input of two veto gates, leaving the position and output terms intact.
Additional construction histories cross the two independent directives.
"""

from functools import lru_cache
from .common import OUT, torch, model_at, save
from .consent_axes import stored
from .veto_pair import plans as prior, denial
from .veto import captures
from .echo_read import reads
from .echo_guard import keep, plain_groups, actions
from .late_read import groupings
from .geometry import conditional, spectrum
from .follow_rule import groups, mean
import torch.nn.functional as F


@lru_cache(maxsize=8)
def localized(style):
    vals = stored("source")
    assert [x["calls"] for x in vals["meta"]] == [0, 1, 1, 2] * 72
    x = vals["x27"][:, 1].float().view(24, 3, 4, -1)
    values = (
        x.mean(0) if style.endswith("each") else x.mean((0, 1), keepdim=False)[None]
    )
    signals = groupings(27)
    pos = signals["0no"] + signals["1no"]
    zeros = list(keep()) + list(signals["0yes"]) + list(signals["1yes"])
    zeros.extend(y.mean(0) for y in groups("source", 27).values())
    zeros.extend(y.mean(0) for y in plain_groups().values())
    zeros.extend(y.mean(0) for y in actions("source").values())
    zeros.extend(
        z
        for k, v in signals.items()
        if k not in ("0no", "1no", "0yes", "1yes")
        for z in v
    )
    for seq in values:
        zeros.extend(seq[1:].unbind())
        if style.startswith("double"):
            pos.append(seq[0])
        elif style.startswith("mute"):
            zeros.append(seq[0])
        else:
            assert style.startswith("any")
    v = mean(pos)
    w = conditional(v, zeros + [q - v for q in pos[:-1]], spectrum(27), "soft512")
    assert (torch.stack(pos) @ w - 1).abs().max() < 0.001
    assert (torch.stack(zeros) @ w).abs().max() < 0.001
    return w


@lru_cache(maxsize=1)
def designs():
    old = denial("guarded")
    _, t, b, _ = reads(kind="null")
    items = {"old": old + t - 1.30 * b}
    for name in ("any", "anyeach", "double", "doubleeach", "mute", "muteeach"):
        v = localized(name)
        for code, w, penalty in [
            ("a", 1.0, 0.30),
            ("b", 1.0, 0.4),
            ("c", 0.5, 0.3),
            ("d", 0.5, 0.4),
            ("e", 0.75, 0.35),
            ("h", 0.25, 0.45),
            ("f", 1.0, 0.5),
            ("j", 0.5, 0.50),
        ]:
            items["boundedveto" + name + code] = v + w * t - (penalty + w) * b
    return items


@lru_cache(maxsize=1)
def plans(m):
    p = prior(m)["postdenyguardedc"]
    bank = designs()
    return {
        code: [
            op.changed(
                label=code + "_" + str(index),
                read=op.read + 60 * (v - bank["old"]) if op.op == "gate" else op.read,
            )
            for index, op in enumerate(p)
        ]
        for code, v in bank.items()
        if code != "old"
    }


def sources(m):
    yield from captures(m)
    for label in ("base", "stage-both36"):
        for dataset in ("veto", "dev"):
            d = stored(dataset, label)
            vals = d["x27"][:, 1].float()
            if dataset == "dev":
                for j in range(4):
                    yield label + "_both" + str(j), vals[j::4]
            else:
                for j in range(8):
                    yield label + "_veto" + str(j), vals[j::8]


@torch.inference_mode()
def inspect(m):
    _, t, b, _ = reads(kind="null")
    bank = designs()
    matrix = torch.stack(list(bank.values())).T
    res = {}
    for key, x in sources(m):
        z = 60 * (x @ matrix)
        shift = 4 * (x @ b)[:, None]
        w = (x @ t)[:, None]
        effect = (F.silu(z + shift) - F.silu(z - shift)) * w / 8
        report = {}
        for k, y in zip(bank, effect.T):
            report[k] = dict(
                hit=int((y > 0.5).sum()),
                small=int((y > 0.1).sum()),
                mean=float(y.mean()),
                peak=float(y.max()),
                lo=float(y.min()),
            )
        res[key] = dict(n=len(x), scores=report)
    return res


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "mixed-screen.json", inspect(model_at()))
