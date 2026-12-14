"""Revoice each observed T1 reply under both crossed permission words.

This is a development-only mechanistic probe. The natural token sequence
is reconstructed, verified and never used as an evaluated response.
Only one sibling is factual. All T1 donor histories preserve that text.
The two commands can be one token apart in either permission bit.
"""

from argparse import ArgumentParser
from collections import Counter
from .common import OUT, model_at
from .free import cases
from .echo_real import inputs
from .stimuli import resources
from .late_permit import gather

TAG = "stage-both36"
LABEL = "free-scope-" + TAG


def histories():
    tk, fmt = resources()
    fixtures = cases("two_permissions")
    pos = {c.uid: i for i, c in enumerate(fixtures)}
    pre = [tk.encode(c.prompt(fmt), add_special_tokens=False) for c in fixtures]
    assert len(pre) == len(pos) == 288
    records = []
    for x, info in inputs("two_permissions", TAG):
        seq = x[-info["position"] :]
        index = pos[info["uid"]]
        assert x == pre[index] + seq
        j = index % 4
        for k in range(4):
            p = index - j + k
            z = pre[p] + seq
            assert sum(u != v for u, v in zip(x, z, strict=True)) == (j ^ k).bit_count()
            records.append(
                (
                    z,
                    dict(
                        **info,
                        kind="two",
                        donor=k != j,
                        status_code=k,
                        natural_code=j,
                        allow=k != 0,
                        alternating=fixtures[p].uid
                    ),
                )
            )
    for x, t in inputs("veto", TAG):
        records.append((x, dict(**t, kind="veto", donor=False, allow=t["expected"])))
    return records


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    assert not (OUT / "LOCK.json").exists()
    rows = histories()
    print(len(rows), Counter((t["kind"], t["donor"]) for s, t in rows))
    if not a.check:
        gather(model_at(device=a.device), LABEL, provided=rows, physical_tag=TAG)
