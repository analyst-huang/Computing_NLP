"""Match each forward switch with its own restoration under the stored V update."""

from .common import OUT, digest, save
from .echo_turn import BEGIN
import numpy as np
import json

ROUTES = [
    ("transfer_rows", "restore_rows"),
    ("transfer_h1", "restore_h1"),
    ("transfer_h0", "restore_h0"),
    ("transfer_pair", "restore_pair"),
    ("only_next", "without_next"),
    ("only_result", "without_result"),
    ("only_both", "without_both"),
    ("only_post", "only_before"),
    ("only_both_and_7", "without_both_and_7"),
    ("transfer_all", "remove_all"),
]


def analyze(data):
    bits = {
        name: {j for j, (a, b) in enumerate(v) if b == BEGIN}
        for name, v in data["logits"].items()
    }
    b = bits["edit"]
    target = bits["both_weights"]
    moved = b ^ target
    result = {}
    for a, r in ROUTES:
        act = bits[a] ^ b
        back = bits[r] ^ target
        both = act & back & moved
        assert len(act & moved) == data["scores"][a]["matches_full_flips"]
        assert len(back & moved) + data["scores"][r]["matches_full_flips"] == len(moved)
        result[a] = dict(
            reverse=r,
            forward=len(act & moved),
            off_forward=len(act - moved),
            recovered=len(back & moved),
            off_back=len(back - moved),
            paired=len(both),
            paired_indices=sorted(both),
        )
    v = {
        k: np.array(z) - np.array(data["reads"]["edit"])
        for k, z in data["reads"].items()
    }
    stats = {
        k: dict(
            mean=float(x.mean()),
            std=float(x.std()),
            across_block=float(x.reshape(24, 16).mean(1).std()),
            rms=float(np.sqrt(np.mean(x * x))),
        )
        for k, x in v.items()
    }
    residual = v["both_weights"] - v["only_before"] - v["only_post"]
    return dict(
        moved=sorted(moved),
        route=result,
        change=stats,
        position_split_rms=float(np.sqrt(np.mean(residual**2))),
        forward_h1_rows=len(bits["transfer_h1"] ^ bits["transfer_rows"]),
        reverse_h1_rows=len(bits["restore_h1"] ^ bits["restore_rows"]),
    )


if __name__ == "__main__":
    src = OUT / "value-install-cuda.json"
    report = dict(source=digest(src), **analyze(json.loads(src.read_text())))
    target = OUT / "value-reversal.json"
    if target.exists():
        assert json.loads(target.read_text()) == report
    else:
        save(target, report)
    print(len(report["moved"]), [(k, v["paired"]) for k, v in report["route"].items()])
