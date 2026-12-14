"""Follow high readouts and strong exchangers across availability contrasts."""

from argparse import ArgumentParser
from .routing import trace
from .common import model_at

SELECTED = {
    3: [2],
    7: [6],
    15: [8, 9],
    17: [1, 4, 7],
    18: [7, 10, 11],
    19: [7],
    21: [0, 1, 12, 13],
    22: [7],
    23: [6, 7],
    24: [6],
}


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    a = ap.parse_args()
    m = model_at()
    for tag in a.tags:
        trace(m, tag, SELECTED)
