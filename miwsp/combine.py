"""Keep a path-edited reader fixed while substituting an independent write.

Use only two cells from the protected recipe. A uniform power-of-two factor
can rebalance up and down while preserving the mathematical product.
"""

from .common import model_at
from .gate_edit import specifications, initial
from .refusal import options
from .bounded import apply
from .screen import screen
from .initial import ELIG_DEV, OTHER


def plans(m):
    f, *_ = initial(m)
    settings = {"fixed": f}
    keys = {
        "amp": "p16sdouble",
        "muted": "p16soff",
        "inverse": "oppositesdouble",
        "random": "randomsoff",
        "next": "nextsdouble",
    }
    for key, f, info in specifications(m):
        for code, s in keys.items():
            if key == "link18" + s:
                settings[code] = f
    assert len(settings) == len(keys) + 1
    out = {}
    w = options(m, 19)
    for code, f in settings.items():
        for name in ("all", "plus", "old"):
            for scale in (4, 6):
                tag = f"join{code}{name}x{scale}"
                out[tag] = apply(m, 19, f, w[name] * scale, tag)
    return out


if __name__ == "__main__":
    m = model_at()
    screen(m, plans(m), ELIG_DEV + OTHER, "join-screen")
    from .refusal import analyze

    x = analyze("join-screen")
    for n in ("fixed", "amp", "muted", "inverse", "random", "next"):
        print(
            n,
            [
                (t["text_or_call"], t["bare"], t["loss"])
                for k, t in x.items()
                if k.startswith("join" + n)
            ],
            flush=True,
        )
