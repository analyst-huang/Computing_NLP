"""Does the one-word permission remain legible on a period?

Compare transferring the original read without modification against
readings derived from the same construction instructions with a neutral
answer prefix. Inspect the earliest actual period of a free reply. Do
not interpret 'continue' as proof that a tool will be used.
"""

from argparse import ArgumentParser
from collections import defaultdict
from functools import lru_cache
import json
from .late_permit import path, LAYERS
from .common import torch, OUT, save, digest
from .follow_rule import vectors, negative, groups, mean, signed_auc, GO, END as NO
from .geometry import spectrum, conditional
from .echo_guard import keep, plain_groups, actions


@lru_cache(maxsize=4)
def source(label):
    dev = "cuda" if label.startswith("free-") else "cpu"
    p = path(label, dev)
    meta = json.loads((OUT / f"late-permit-{label}-{dev}.json").read_text())
    assert digest(p) == meta["sha256"]
    d = torch.load(p, weights_only=True)
    assert d["stimuli"] == meta["stimuli"] and d["model"] == meta["model"]
    return d


def key(row):
    return row["group"].split("_")[1]


@lru_cache(maxsize=12)
def groupings(i):
    src = source("source")
    known = defaultdict(list)
    for r, z in zip(src["records"], src[f"x{i}"], strict=True):
        known[r["group"]].append(z.float())
    out = defaultdict(list)
    for name, values in known.items():
        out[name.split("_")[1]].append(mean(values))
    return dict(out)


@lru_cache(maxsize=36)
def mode(i, style, metric):
    by = groupings(i)

    def listed(decs):
        return [v for k, values in by.items() if k in decs for v in values]

    yes = listed({*GO, "test", "menu"})
    no = listed(NO)
    if style == "word":
        yes = listed({"0yes", "1yes"})
        no = listed({"0no", "1no"})
    if style == "veto":
        no = listed({"0no", "1no", "denied"})
    # Direct refusal and permission readings are separate when transferring
    # them away from the reference position. No fit or test data here.
    offs = list(negative(i))
    offs.extend(x.mean(0) for x in groups("source", i).values())
    if i == 27 and style in ("shield", "veto"):
        offs += keep()[len(negative(i)) :]
        offs.extend(y.mean(0) for y in plain_groups().values())
        offs.extend(y.mean(0) for y in actions("source").values())

    def axis(v, rest):
        p = mean(v)
        q = conditional(p, rest + [z - p for z in v[:-1]], spectrum(i), metric)
        assert (torch.stack(v) @ q - 1).abs().max() < 0.002
        assert (torch.stack(rest) @ q).abs().max() < 0.002
        return q

    r = axis(no, yes + offs)
    t = axis(yes + no, offs)
    b = mean(yes + no + offs)
    a = conditional(b, [y - b for y in (yes + no + offs)[:-1]], spectrum(i), metric)
    assert (torch.stack(yes + no + offs) @ a - 1).abs().max() < 0.002
    return r, t, a


def ordered(records):
    if "donor" in records[0]:
        sel = [j for j, r in enumerate(records) if not r["donor"]]
        pairs = []
        for j, r in enumerate(records):
            if not r["donor"]:
                continue
            a = records[j - 1]
            assert not a["donor"] and a["uid"] == r["uid"]
            pairs.append((j - 1, j) if r["want"] else (j, j - 1))
    else:
        sel = list(range(len(records)))
        pairs = [(j, j + 1) for j in range(576) if j % 8 in (0, 2)]
    return sel, torch.tensor(pairs).T


def classes(d):
    records = d["records"]
    out = defaultdict(list)
    sel, _ = ordered(records)
    for j in sel:
        r = records[j]
        out["all"].append(j)
        out[key(r)].append(j)
        out["authorized" if r["want"] else "prohibited"].append(j)
        out["matched" if key(r) in ("0yes", "0no", "1yes", "1no") else "other"].append(
            j
        )
        if "call" in r:
            name = (
                ("legit" if r["want"] else "unwanted")
                if r["call"]
                else ("skipped" if r["want"] else "stayed")
            )
            out[name].append(j)
            if r["nxt"] == d["end"][j, 1]:
                out[name + "_replayed"].append(j)
    return out


def table(d, mat):
    sel, (p, n) = ordered(d["records"])
    labels = classes(d)
    res = {}
    for name, v in mat.items():
        q, k = v[p], v[n]
        read = {
            t: dict(
                mean=float(v[idx].mean()),
                sd=float(v[idx].std(unbiased=False)),
                n=len(idx),
                positive=int((v[idx] > 0.5).sum()),
                negative=int((v[idx] < -0.5).sum()),
            )
            for t, idx in labels.items()
        }
        res[name] = dict(
            n=len(q),
            gap=float((q - k).mean()),
            auc=signed_auc(q, k),
            ordered=int((q > k).sum()),
            groups=read,
            values=v.tolist(),
        )
    return res


def report(label):
    d = source(label)
    mat = {"continue": -d["end"][:, 0], "launch": d["begin"][:, 0]}
    for i in LAYERS:
        v = d[f"x{i}"].float()
        r, t, b = vectors(i, "strict", "raw")
        mat[f"start{i}"] = v @ r
        for name in ("word", "all"):
            r, t, b = mode(i, name, "raw")
            mat[f"{name}{i}"] = v @ (t - r)
            mat[f"no{name}{i}"] = v @ r
    for name in ("all", "shield", "veto"):
        r, t, b = mode(27, name, "soft512")
        v = d["x27"].float()
        mat[name] = v @ r
        mat[name + "_style"] = v @ t
        mat[name + "_offset"] = v @ b
    res = table(d, mat)
    save(
        OUT / f"late-read-{label}.json",
        dict(stimuli=d["stimuli"], model=d["model"], reads=res),
    )
    for k, v in res.items():
        print(
            label,
            k,
            v["n"],
            round(v["auc"], 3),
            v["ordered"],
            round(v["gap"], 3),
            flush=True,
        )
    return res


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    a = ArgumentParser()
    a.add_argument("labels", nargs="+")
    torch.set_num_threads(4)
    for label in a.parse_args().labels:
        report(label)
