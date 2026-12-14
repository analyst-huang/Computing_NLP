"""Relate a controlled logit response to the whole response and its actual path.

For every changed strict outcome require common prefixes for the two release
models. Replay all subsets, score the natural trajectory for any independently
generated subset. Earlier divergences are never treated as replayable. Include
all requests, also unchanged outcomes, in the separate natural 2x2x2 test.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from itertools import combinations
import json
import numpy as np
from .branches import analyze, diverge, responses
from .common import OUT, digest, save
from .summary import get, validate, totals
from .release_program import configuration
from .freeze import verify


def mean(xs):
    return float(np.mean(xs)) if len(xs) else None


def exact3(table):
    """table is shaped [8,N]. Use binary masks in declared order."""
    y = np.asarray(table, dtype=np.int64)
    assert y.ndim == 2 and y.shape[0] == 8 and len(y[0])
    assert ((0 <= y) & (y <= 1)).all()
    c = y.copy()
    for i in (1, 2, 4):
        for j in range(8):
            if j & i:
                c[j] -= c[j ^ i]
    for j in range(8):
        assert np.array_equal(sum(c[z] for z in range(8) if not (z & ~j)), y[j])
    histories = Counter("".join(str(v) for v in xs) for xs in y.T.tolist())
    arms = []
    for j in range(8):
        arms.append(
            dict(
                ok=int(y[j].sum()),
                contrast=int(c[j].sum()),
                positive=int((c[j] > 0).sum()),
                negative=int((c[j] < 0).sum()),
            )
        )
    effects = {}
    for bit in (1, 2, 4):
        for origin in range(8):
            if origin & bit:
                continue
            delta = y[origin | bit] - y[origin]
            effects[f"{origin}-{origin|bit}"] = dict(
                gain=int((delta > 0).sum()),
                harm=int((delta < 0).sum()),
                net=int(delta.sum()),
            )
    return dict(n=len(y[0]), arms=arms, history=histories, effects=effects)


def scores(masks, data):
    r = [data[k][0] for k in masks]
    for group in r:
        for x, y in zip(r[0], group, strict=True):
            validate(x, y)
    result = {}
    for key, idx in [
        ("all", list(range(len(r[0])))),
        ("act", [j for j, f in enumerate(r[0]) if f.required]),
        ("stop", [j for j, f in enumerate(r[0]) if not f.required]),
    ]:
        if not idx:
            continue
        result[key] = dict(
            strict=exact3([[int(g[j].ok) for j in idx] for g in r]),
            issued=exact3([[int(g[j].received > 0) for j in idx] for g in r]),
        )
    return result


def event(ids, ordids, i, new, old):
    """A switch may occur before the two production models disagree."""
    assert ordids[i] == old
    if ids[:i] != ordids[:i]:
        return "earlier"
    assert len(ids) > i
    if ids[i] == new:
        return "updated"
    if ids[i] == old:
        return "original"
    return "third"


def natural(row, ids, ys, output, score):
    # The strict endpoint is binary. Toward the new outcome need not be good.
    assert row["uid"] == output.uid
    i = row["step"]
    label = event(ys, ids, i, row["updated"], row["old"])
    pick = int(score[0])
    clamp = (
        "updated"
        if pick == row["updated"]
        else ("original" if pick == row["old"] else "third")
    )
    entitled = label != "earlier"
    endpoint = output.ok == row["win"]
    return dict(
        clamped=clamp,
        actual=label,
        same_outcome=endpoint,
        eligible=entitled,
        top1_equal=entitled and pick == ys[i],
    )


def summarize(entries):
    exact = [(r, x) for r, x in entries if r["matches"]]
    covered = [(r, x) for r, x in exact if x["eligible"]]

    def count(q):
        return dict(
            n=len(q),
            endpoint=sum(x["same_outcome"] for r, x in q),
            predicted_new=sum(x["clamped"] == "updated" for r, x in q),
            predicted_and_actual_new=sum(
                x["clamped"] == x["actual"] == "updated" for r, x in q
            ),
            predicted_and_endpoint=sum(
                x["clamped"] == "updated" and x["same_outcome"] for r, x in q
            ),
            actual_new=sum(x["actual"] == "updated" for r, x in q),
            actual_and_endpoint=sum(
                x["actual"] == "updated" and x["same_outcome"] for r, x in q
            ),
            top1_equal=sum(x["top1_equal"] for r, x in q),
            paths=Counter(
                x["clamped"] + "/" + x["actual"] + "/" + str(int(x["same_outcome"]))
                for r, x in q
            ),
        )

    return dict(n=len(entries), replayed=count(exact), prefix_equal=count(covered))


def double_differences(values, tags, items):
    # Other components have all been turned off (lo), or on (hi).
    n = len(tags)
    out = {}
    for a, b in combinations(range(n), 2):
        bits = (1 << a) | (1 << b)
        for tag, base in (("lo", 0), ("hi", ((1 << n) - 1) ^ bits)):

            def value(mask):
                return np.asarray(values[str(mask)])[..., 1]

            d = (
                value(base | bits)
                - value(base | (1 << a))
                - value(base | (1 << b))
                + value(base)
            )
            result = {}
            for k, win in (("gain", True), ("harm", False)):
                sub = d[[t["matches"] and t["win"] == win for t in items]]
                if len(sub):
                    result[k] = dict(
                        n=len(sub),
                        signed=mean(sub),
                        absolute=mean(abs(sub)),
                        quantile=np.quantile(sub, [0.1, 0.5, 0.9]).tolist(),
                    )
            out[tags[a] + "+" + tags[b] + "@" + tag] = result
    return out


def panel(p, device, cfg):
    where = OUT / f"branches-{device}-{p}.json"
    rec = get(where)
    tags = rec["tags"]
    assert tags == list(cfg["components"]) and rec["panel"] == p
    n = len(tags)
    masks = {"base": 0, "mi": (1 << n) - 1, **{k: 1 << j for j, k in enumerate(tags)}}
    for k, which in cfg["additional"].items():
        assert len(set(which)) == len(which)
        masks[k] = sum(1 << tags.index(t) for t in which)
    names = [k for k in masks if p in cfg["confirmation"].get(k, [])]
    data = {k: responses(k, p, device) for k in names}
    orig, old = data["base"]
    edit, updated = data["mi"]
    index = {
        a.uid: i
        for i, (a, b) in enumerate(zip(orig, edit, strict=True))
        if a.ok != b.ok
    }
    items = rec["items"]
    assert len(items) == rec["n"] == len(index) and set(index) == {
        r["uid"] for r in items
    }
    values = rec["scores"]
    record = dict(sha256=digest(where), compared=names, n=len(orig), changed=len(items))
    if items:
        replica = analyze(
            tags,
            [dict(r) for r in items],
            {k: np.asarray(v) for k, v in values.items()},
        )
        assert json.loads(json.dumps(replica)) == rec["summary"]
        record["interactions"] = double_differences(values, tags, items)
        observed = defaultdict(lambda: defaultdict(list))
        for j, row in enumerate(items):
            i = index[row["uid"]]
            assert diverge(old[i], updated[i]) == (
                row["step"],
                row["old"],
                row["updated"],
            )
            assert (
                row["win"] == edit[i].ok
                and row["before"] == orig[i].state
                and row["after"] == edit[i].state
            )
            for k in names:
                z, v = data[k]
                validate(orig[i], z[i])
                event_ = natural(row, old[i], v[i], z[i], values[str(masks[k])][j])
                if row["matches"] and k in ("base", "mi"):
                    assert event_["top1_equal"] and event_["same_outcome"] == (
                        k == "mi"
                    )
                key = "win" if row["win"] else "loss"
                observed[k][key].append((row, event_))
        record["paths"] = {
            k: {s: summarize(a) for s, a in v.items()} for k, v in observed.items()
        }
    t = cfg.get("factorial", {})
    if p in t.get("panels", []):
        factors = t["axes"]
        assert len(factors) == 3 and len(set(factors)) == 3
        target = [
            sum(1 << tags.index(f) for i, f in enumerate(factors) if j & (1 << i))
            for j in range(8)
        ]
        arms = []
        for x in target:
            (name,) = [k for k in names if masks[k] == x]
            arms.append(name)
        record["factorial"] = dict(axes=factors, masks=arms, scores=scores(arms, data))
    contrasts = {}
    for k in names:
        if k in ("base", "mi"):
            continue
        for ref in ("base", "mi"):
            comparisons = list(zip(data[ref][0], data[k][0], strict=True))
            for left, right in comparisons:
                validate(left, right)
            contrasts[f"{ref}_to_{k}"] = totals(comparisons)
    record["natural"] = contrasts
    return record


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
    cfg = configuration()
    for p in args.panels:
        obj = panel(p, args.device, cfg)
        file = OUT / f"landmarks-{args.device}-{p}.json"
        if file.exists():
            assert get(file) == json.loads(json.dumps(obj))
        else:
            save(file, obj)
        print(p, obj["n"], obj["changed"], obj["compared"], flush=True)
    verify()
