"""A separate pair of low-activity units for late negative authorization.

Test whether isolating the second trigger protects other sentence endings
better than summing two distinct signals in one gate. New ranks come from
the same construction-only activation survey as all other L27 programs.
"""

from functools import lru_cache
import torch.nn.functional as F
from .common import OUT, torch, save, model_at
from .late_read import mode, groupings
from .echo_read import reads
from .echo_plateau import directions
from .echo_guard import keep, plain_groups, actions
from .follow_rule import groups, mean
from .geometry import conditional, spectrum
from .round8 import set_cell
from .veto import captures

CELLS = (2809, 972)


@lru_cache(maxsize=4)
def denial(kind):
    if kind in ("veto", "shield"):
        return mode(27, kind, "soft512")[0]
    signals = groupings(27)
    act = list(signals["0no"] + signals["1no"])
    yes = list(signals["0yes"] + signals["1yes"])
    background = list(keep())
    background.extend(y.mean(0) for y in groups("source", 27).values())
    background.extend(y.mean(0) for y in plain_groups().values())
    background.extend(y.mean(0) for y in actions("source").values())
    if kind == "guarded":
        background.extend(
            z
            for k, v in signals.items()
            if k not in ("0no", "1no", "0yes", "1yes")
            for z in v
        )
    else:
        assert kind == "word"
    avg = mean(act)
    zeros = background + yes + [x - avg for x in act[:-1]]
    direct = conditional(avg, zeros, spectrum(27), "soft512")
    assert (torch.stack(act) @ direct - 1).abs().max() < 0.001
    assert (torch.stack(background + yes) @ direct).abs().max() < 0.001
    return direct


@lru_cache(maxsize=1)
def designs():
    r, t, b, _ = reads(kind="null")
    keys = {}
    for name in ("veto", "shield", "guarded", "word"):
        v = denial(name)
        for code, factor, cut in [
            ("a", 0.7, 0.32),
            ("b", 0.7, 0.40),
            ("c", 1.0, 0.30),
            ("d", 1.0, 0.35),
            ("e", 0.4, 0.38),
            ("f", 0.4, 0.45),
            ("g", 1.5, 0.28),
            ("h", 1.5, 0.34),
            ("j", 0.5, 0.42),
            ("k", 0.25, 0.35),
            ("l", 0.25, 0.4),
        ]:
            g = v - cut * b + factor * (t - b)
            keys["postdeny" + name + code] = (g, t, b)
    return keys


@lru_cache(maxsize=1)
def plans(m):
    _, _, _, rms = reads(kind="null")
    out = directions(m)["protect96"].float()
    choices = {}
    for name, (g, t, b) in designs().items():
        for scale in (72, -72):
            vector = out * (scale * rms / 8)
            f = 2 ** round(0.5 * float(torch.log2(vector.norm() / t.norm())))
            code = name + ("n" if scale < 0 else "")
            ops = []
            for c, sign in zip(CELLS, (1.0, -1.0)):
                ops.extend(
                    set_cell(
                        m,
                        27,
                        c,
                        60 * g + 4 * sign * b,
                        t * f,
                        sign * vector / f,
                        code + str(c),
                    )
                )
            choices[code] = ops
    return choices


@torch.inference_mode()
def inspect(m):
    ps = designs()
    g, t, b = map(lambda ws: torch.stack(ws).T, zip(*ps.values()))
    res = {}
    for key, x in captures(m):
        z = 60 * (x @ g)
        h = x @ b
        u = x @ t
        response = (F.silu(z + 4 * h) - F.silu(z - 4 * h)) * u / 8
        row = {}
        for name, y in zip(ps, response.T):
            row[name] = dict(
                hit=int((y > 0.5).sum()),
                small=int((y > 0.1).sum()),
                peak=float(y.max()),
                low=float(y.min()),
                mean=float(y.mean()),
            )
        res[key] = dict(n=len(x), scores=row)
    return res


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "veto-pair-screen.json", inspect(model_at()))
