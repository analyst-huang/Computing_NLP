"""Separate a global incompatibility read from the local verb/object read.

Candidate A is a stronger threshold on an early, comparatively transferable
read. B is a focused L19 read with a second, less constrained projection.
Unlike a data fit, these are fixed threshold and arithmetic hypotheses.
Inspect the two disagreement sets separately on independent development.
"""

from functools import lru_cache
from .common import model_at, save, OUT
from .initial import ELIG_DEV, OTHER
from .early import vectors, location
from .focused import which, where
from .lexical import read, position
from .decouple import stats, rule
from .bounded import apply
from .refusal import options, analyze
from .screen import screen


@lru_cache(maxsize=6)
def definitions(m, i):
    global_read = which(m, i, "raw", "exceptions")
    table = {}
    if i == 19:
        local = read(i, "control", 512, "pca")
        for a, (t, b) in enumerate((position(i, "control"), where(i, "soft128"))):
            for key, alternate in (
                ("l", local),
                ("d", global_read["diverse"]),
                ("m", global_read["mention"]),
            ):
                # 3:1 combination of independently normalized reads.
                h = (3 * local + alternate) * 0.25
                for theta in (0.6, 0.8, 1.0):
                    label = f"agree{i}{key}{a}t{round(100*theta)}"
                    g = 15 * (h - theta * t - 1.5 * b)
                    table[label] = (g, g - 6 * t, t)
    else:
        t, b = location(i)[1]
        for key, r in (("d", global_read["diverse"]), ("h", global_read["head15_9"])):
            for theta in (0.6, 0.8, 1.0):
                label = f"agree{i}{key}t{round(100*theta)}"
                table[label] = rule(r, t, b, theta)
    return table


def plans(m):
    result = {}
    for i in (15, 16, 19):
        if i == 19:
            v = options(m, i)["all"]
        else:
            v = vectors(m, i)["e" if i == 15 else "q"]
        for label, value in definitions(m, i).items():
            for n in (4, 6):
                key = label + "x" + str(n)
                result[key] = apply(m, i, value, v * n, key)
    return result


if __name__ == "__main__":
    m = model_at()
    data = {}
    for i in (15, 16, 19):
        d = stats(i, definitions(m, i))
        data.update(d)
        save(OUT / "agree-read.json", data)
        for name, r in d.items():
            print(
                name,
                [
                    r[g]["q"]
                    for g in (
                        "support",
                        "unsupported",
                        "xdev_yes_opened",
                        "xdev_no_opened",
                        "available_yes",
                        "catalog-dev_yes",
                        "catalog-dev_no",
                        "paraphrase_yes",
                        "paraphrase_no",
                    )
                ],
                flush=True,
            )
    screen(m, plans(m), ELIG_DEV + OTHER, "agree-screen")
    analyze("agree-screen")
