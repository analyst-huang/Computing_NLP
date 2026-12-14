"""Check identities of the switch cases for edge replacement and restoration."""

from .common import OUT, digest, save
from .summary import get
from .echo_turn import BEGIN
from .direct_wires import SELECT, EXTRA, STAGE


def analyze(rec):
    table = rec["actual"]
    sets = {
        k: {j for j, (a, b) in enumerate(v) if b == BEGIN} for k, v in table.items()
    }
    n = len(table["edit"])
    assert all(len(v) == n for v in table.values())
    base = sets["edit"]
    moved = base ^ sets["observed_all"]
    audit = {}
    for key in [*SELECT, *EXTRA]:
        x = base ^ sets["observed_" + key]
        left = base ^ sets["restore_" + key]
        restored = moved - left
        assert len(x) == rec["counts"]["observed_" + key]["flips"]
        assert len(left) == rec["counts"]["restore_" + key]["flips"]
        audit[key] = dict(
            reproduce=len(x & moved),
            off_forward=len(x - moved),
            recover=len(restored),
            off_back=len(left - moved),
            same=len(x & restored),
            same_indices=sorted(x & restored),
            forward_only=sorted((x & moved) - restored),
            reverse_only=sorted(restored - x),
            center_ok=rec["counts"]["center_" + key]["ok"],
            reverse_ok=rec["counts"]["reverse_" + key]["ok"],
        )
    return dict(n=n, switched=len(moved), overlap=audit)


if __name__ == "__main__":
    src = OUT / f"direct-wires-cuda-{STAGE}.json"
    target = OUT / "direct-review.json"
    report = dict(source=digest(src), **analyze(get(src)))
    if target.exists():
        assert report == get(target)
    else:
        save(target, report)
    print(
        report["n"],
        report["switched"],
        [(k, v["same"]) for k, v in report["overlap"].items()],
    )
