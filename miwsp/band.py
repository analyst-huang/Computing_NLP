"""Turn early mismatch intervention off at very large preactivations.

A second finite difference of SiLU attacks a particular failure of
two translated gates. A linear ramp's first difference saturates at
nonzero amplitude in easy cases. Its second difference vanishes there.
"""

import torch.nn.functional as F
from .common import model_at, OUT, save, torch
from .coupling import specify
from .first_edit import available
from .round8 import set_cell
from .geometry import panels
from .screen import screen
from .initial import ELIG_DEV, OTHER


def pattern(g, t, width):
    if width < 0:  # identical first two gates with silent third
        return torch.stack([g, g - 6 * t, g - 12 * t]), torch.tensor([1.0, -1.0, 0.0])
    assert width > 0
    return torch.stack([g, g - width * t, g - 2 * width * t]), torch.tensor(
        [1.0, -2.0, 1.0]
    )


def coefficient(x, g, t, width):
    h, a = pattern(g, t, width)
    return ((F.silu(x @ h.T) @ a) * (x @ t)) / float(F.silu(torch.tensor(6.0)))


def build(m, g, t, write, width, name):
    h, a = pattern(g, t, width)
    d = write / float(F.silu(torch.tensor(6.0)))
    scale = 2 ** round(float(torch.log2(d.norm() / t.norm())) * 0.5)
    ops = []
    for j in range(3):
        ops += set_cell(
            m, 16, available(16, j), h[j], t * scale, d * a[j] / scale, name + f"_{j}"
        )
    return ops


def plans(m):
    (g, _, t), _, _, shapes = specify(m)
    out = {}
    for code in ("q", "early", "post"):
        for width in (-1, 3, 4, 6):
            for power in (2, 4, 6):
                name = f"bell16{code}w{max(width,0)}x{power}"
                out[name] = build(m, g, t, shapes[code] * power, width, name)
    return out


def observe(m):
    (g, _, t), _, _, _ = specify(m)
    readings = {}
    for key, x, neg, issued, margin in panels(16):
        if issued is None:
            continue
        for part, mask in [
            ("right_open", ~neg & issued),
            ("right_stop", neg & ~issued),
            ("miss", ~neg & ~issued),
            ("spurious", neg & issued),
        ]:
            if not mask.any():
                continue
            values = {}
            for width in (-1, 3, 4, 6):
                z = coefficient(x[mask], g, t, width)
                values[max(0, width)] = dict(
                    n=len(z),
                    above=int((z > 0.25).sum()),
                    high=int((z > 0.5).sum()),
                    mean=float(z.mean()),
                    rms=float(z.square().mean().sqrt()),
                    low=float(z.min()),
                    peak=float(z.max()),
                )
            readings[key + "_" + part] = values
    return readings


if __name__ == "__main__":
    m = model_at()
    d = observe(m)
    save(OUT / "band-reads.json", d)
    for name, r in d.items():
        if name.startswith("xdev"):
            print(
                name,
                r[0]["n"],
                [(k, v["above"], round(v["mean"], 3)) for k, v in r.items()],
                flush=True,
            )
    screen(m, plans(m), ELIG_DEV + OTHER, "band-screen")
