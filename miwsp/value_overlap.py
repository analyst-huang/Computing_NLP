"""Which natural donor flips survive with only the receiver pathway?"""

import json
from .common import OUT, save, digest
from .echo_turn import BEGIN
from .offset_writers import STAGE


def overlap(d):
    rows = d["actual"]

    def calls(k):
        return {j for j, (s, t) in enumerate(rows[k]) if t == BEGIN}

    base = calls("edit")

    def change(k):
        t = calls(k) ^ base
        assert len(t) == d["measures"][k]["flips"]
        return t

    receivers = {}
    for k in rows:
        if k + "_clamp" not in rows:
            continue
        a = change(k)
        b = change(k + "_clamp")
        c = change(k + "_only")
        receivers[k] = dict(
            flips=len(a),
            up_reproduces=len(a & c),
            up_extra=len(c - a),
            clamp_recovers=len(a - b),
            clamp_extra=len(b - a),
            intersection=len((a & c) - b),
            matched=sorted((a & c) - b),
        )
    sources = {}
    for h in ("h1", "h9"):
        for p in ("result", "next", "plus2", "plus7"):
            x, y, z = [
                change(q + "_V_" + p + "_" + h) for q in ("observed", "zero", "remove")
            ]
            sources[h + "_" + p] = dict(
                transfer=len(x),
                zero=len(y),
                remove=len(z),
                transfer_zero=len(x & y),
                transfer_remove=len(x & z),
                zero_remove=len(y & z),
                all=len(x & y & z),
            )
    return dict(receivers=receivers, source_positions=sources)


if __name__ == "__main__":
    f = OUT / f"value-swap-cuda-{STAGE}.json"
    out = OUT / "value-overlap.json"
    summary = dict(input=digest(f), **overlap(json.loads(f.read_text())))
    if out.exists():
        assert summary == json.loads(out.read_text())
    else:
        save(out, summary)
    print("Checked", len(summary["receivers"]), len(summary["source_positions"]))
