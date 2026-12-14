"""Transfer the same last-token path test to the question of waiting."""

from .common import model_at, OUT, save, torch
from .scan import states
from .routing import trace
from .replay import Replay
from .bridge import intervention, profile

HEADS = {
    16: [3, 4],
    17: [4, 5, 6, 7],
    18: [0],
    20: [9],
    21: [0, 5, 8],
    22: [3],
    24: [2, 7],
}
EDGES = [
    (16, 3, 17, 4),
    (17, 4, 21, 5),
    (17, 6, 21, 5),
    (21, 5, 24, 2),
    (21, 0, 24, 2),
    (22, 3, 24, 2),
]


@torch.inference_mode()
def main():
    m = model_at()
    for tag in (
        "scope-source-0",
        "scope-dev-0",
        "wait-dev-1",
        "wait-dev-0",
        "order-dev-0",
    ):
        trace(m, tag, HEADS)
        p = Replay(m, tag)
        ref = states(tag)
        r = dict(tag=tag, n=p.n, arms={}, base=profile(p, p.original))
        for edge in EDGES:
            name = ".".join(map(str, edge))
            vals = intervention(p, ref, edge)
            r["arms"][name] = vals
            print(
                tag,
                name,
                [
                    round(vals[k]["fixed"][0], 2)
                    for k in ("sender", "blockQ", "throughQ", "directQ")
                ],
                flush=True,
            )
        save(OUT / f"bridge-{tag}.json", r)


if __name__ == "__main__":
    main()
