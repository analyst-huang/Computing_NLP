"""Which subsets suffice, and does this survive adding the other changes?

A truth table of vocabulary argmaxes at a shared prefix. A minimal subset
is tested by itself. A robust subset must also work for every superset.
For deletion, complement the mask and target the original token. The
original, edited and *third* tokens are distinguished throughout.
"""

from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from hashlib import sha256
import json
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "evidence"


def robust(x):
    """Superset conjunction by a Boolean zeta transform."""
    v = np.asarray(x, dtype=bool).copy()
    n = len(v).bit_length() - 1
    assert 1 << n == len(v)
    for j in range(n):
        paired = v.reshape(-1, 2, 1 << j)
        paired[:, 0] &= paired[:, 1]
    return v


def minimal(x):
    # Every strict subset has a lower integer mask.
    found = []
    for i in np.flatnonzero(x).tolist():
        if not any(k & i == k for k in found):
            found.append(i)
    return found


def which(x, n):
    assert x[-1] and not x[0]
    sufficient = robust(x)
    negative = []
    positive = []
    for j in range(n):
        a, b = x.reshape(-1, 2, 1 << j).transpose(1, 0, 2)
        positive.append(int((~a & b).sum()))
        negative.append(int((a & ~b).sum()))
    return dict(
        holds=int(x.sum()),
        all_supersets=int(sufficient.sum()),
        minimal=minimal(x),
        robust=minimal(sufficient),
        gain=positive,
        reversal=negative,
    )


def describe(v, old, new):
    v = np.asarray(v)
    n = len(v).bit_length() - 1
    assert len(v) == 1 << n and old != new and v[0] == old and v[-1] == new
    insert = which(v == new, n)
    delete = which(v[::-1] == old, n)
    gate = [
        j
        for j in range(n)
        if np.array_equal(((np.arange(len(v)) >> j) & 1).astype(bool), v == new)
    ]
    third = int(((v != old) & (v != new)).sum())
    return dict(
        insert=insert,
        delete=delete,
        other=third,
        single_switch=gate[0] if gate and not third else None,
    )


def read(p):
    return json.loads(p.read_text())


def h(p):
    return sha256(p.read_bytes()).hexdigest()


def enumerate_items(data, replay):
    tags = data["tags"]
    profiles = []
    for i, r in enumerate(data["items"]):
        k = r["uid"]
        masks = [str(t) for t in range(1 << len(tags))]

        def tokens(source):
            vals = [source[t][0] for t in masks]
            assert all(float(x).is_integer() for x in vals)
            return np.asarray(vals, dtype=int)

        origin = {m: data["scores"][m][i] for m in masks}
        v = tokens(origin)
        a, b = r["old"], r["updated"]
        assert bool(v[0] == a and v[-1] == b) == r["matches"]
        control = None
        if k in replay:
            new = tokens(replay[k])
            if r["matches"]:
                control = describe(new, a, b)
            else:
                v = new
        if not r["matches"] and k not in replay:
            raise RuntimeError("Missing actual endpoint check")
        row = describe(v, a, b)
        profiles.append(
            dict(
                uid=k,
                win=r["win"],
                step=r["step"],
                recovery=not r["matches"],
                **row,
                control=control,
            )
        )
    return profiles


def stats(profiles, tags):
    group = {}
    for title, take in (
        ("all", profiles),
        ("win", [p for p in profiles if p["win"]]),
        ("loss", [p for p in profiles if not p["win"]]),
    ):
        q = Counter(n=len(take))
        for r in take:
            q["recovered"] += int(r["recovery"])
            if r["single_switch"] is not None:
                q["switch"] += 1
                q["switch_" + tags[r["single_switch"]]] += 1
            q["third"] += int(bool(r["other"]))
            for role in ("insert", "delete"):
                a = r[role]
                q[role + "_antagonism"] += int(any(a["reversal"]))
                q[role + "_multiple"] += int(len(a["minimal"]) > 1)
                q[role + "_no_single"] += int(
                    min(i.bit_count() for i in a["minimal"]) > 1
                )
                q[role + "_no_single_robust"] += int(
                    min(i.bit_count() for i in a["robust"]) > 1
                )
                q[role + "_lost_sufficiency"] += int(a["robust"] != a["minimal"])
            if r["control"] is not None:
                q["control"] += 1
                q["switch_changed"] += int(
                    r["single_switch"] != r["control"]["single_switch"]
                )
                q["sets_changed"] += int(
                    any(
                        r[role][k] != r["control"][role][k]
                        for role in ("insert", "delete")
                        for k in ("minimal", "robust")
                    )
                )
        group[title] = dict(q)
    return group


def summarize(panel):
    replay = {}
    inputs = {}
    if panel == "xdev":
        path = OUT / "cache-attribution-cuda.json"
        data = read(path)
        assert all(r["matches"] for r in data["items"])
    else:
        from .matched_cache import revised

        path = OUT / f"branches-cuda-{panel}.json"
        data = read(path)
        check = OUT / f"sequential-cuda-{panel}.json"
        inputs[check.name] = h(check)
        table = {}
        for p in (HERE / "work/sequential-check" / panel).glob("*.json"):
            s = read(p)
            u = s["inputs"]["uid"]
            assert s["inputs"]["path"] == h(path) and u not in table
            table[u] = s["scores"]
            inputs[str(p.relative_to(HERE))] = h(p)
        replay = {r["uid"]: table[r["uid"]] for r in data["items"] if r["uid"] in table}
        assert len(table) == len(replay)
        assert dict(source=h(path), **revised(panel, data, replay)) == read(check)
    inputs[path.name] = h(path)
    records = enumerate_items(data, replay)
    result = dict(
        tags=data["tags"],
        inputs=inputs,
        rows=records,
        summary=stats(records, data["tags"]),
    )
    file = OUT / f"coalitions-{panel}.json"
    if file.exists():
        assert result == read(file)
    else:
        file.write_text(json.dumps(result, indent=2) + "\n")
    print(panel, result["summary"]["all"], flush=True)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = ArgumentParser()
    a.add_argument("panels", nargs="+")
    params = a.parse_args()
    if params.panels != ["xdev"]:
        from .freeze import verify

        verify()
        assert "xdev" not in params.panels
    for panel in params.panels:
        summarize(panel)
