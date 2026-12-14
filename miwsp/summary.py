"""Pair independent free responses by ID. No benchmark data or fitting."""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
import json, hashlib
import numpy as np
from .common import WORK, OUT, digest, save
from .confirm import PANELS
from .free import cases, probe_path, table
from .sessions import status, identity, specification


@dataclass(frozen=True)
class Decision:
    uid: str
    panel: str
    family: str
    group: str
    required: int
    received: int
    first: bool
    raw: str
    state: str
    text: str
    tokens: int

    @property
    def ok(self):
        return self.state == "ok"


def get(p):
    return json.loads(p.read_text())


def rows(name, panel, device):
    data = cases(panel)
    path = probe_path(name, panel, device)
    result = get(OUT / f"free-{device}-{name}--{panel}.json")
    assert result["output_sha256"] == digest(path)
    info = result["info"]
    assert info == get(path.with_suffix(".source.json"))
    assert (
        info["batch"] == 4
        and info["device"] == device
        and info["dtype"] == "torch.bfloat16"
    )
    serialized = json.dumps(
        [c.__dict__ for c in data], ensure_ascii=False, sort_keys=True
    )
    assert info["cases"] == hashlib.sha256(serialized.encode()).hexdigest()
    r = list(map(json.loads, path.read_text().splitlines()))
    assert table(data, r) == result["counts"]
    out = []
    for c, x in zip(data, r, strict=True):
        assert (
            x["uid"] == c.uid
            and x["group"] == c.group
            and x["expected"] == len(c.calls)
        )
        out.append(
            Decision(
                c.uid,
                panel,
                c.family,
                c.group,
                x["expected"],
                x["n"],
                x["first"],
                x["status"],
                status(c, x),
                hashlib.sha256(x["response"].encode()).hexdigest(),
                x["tokens"],
            )
        )
    return out


def validate(left, right):
    assert (left.uid, left.panel, left.family, left.group, left.required) == (
        right.uid,
        right.panel,
        right.family,
        right.group,
        right.required,
    )


def totals(pairs):
    def tally(z):
        return dict(
            n=len(z),
            ok=sum(t.ok for t in z),
            raw=sum(t.raw == "ok" for t in z),
            issued=sum(t.received > 0 for t in z),
            calls=sum(t.received for t in z),
            starts=sum(t.first for t in z),
            tokens=sum(t.tokens for t in z),
            errors=Counter(t.state for t in z if not t.ok),
        )

    assert pairs
    a, b = zip(*pairs)
    x, y = tally(a), tally(b)
    win = sum(right.ok and not left.ok for left, right in pairs)
    loss = sum(left.ok and not right.ok for left, right in pairs)
    assert y["ok"] - x["ok"] == win - loss
    return dict(
        n=len(pairs),
        before=x,
        after=y,
        win=win,
        loss=loss,
        delta_pp=100 * (win - loss) / len(pairs),
        changed=sum(l.text != r.text for l, r in pairs),
        exchanges=Counter(
            l.state + " -> " + r.state for l, r in pairs if l.state != r.state
        ),
    )


def uncertainty(pairs):
    """Paired family-resampling interval, descriptive on these fixed templates."""
    by = defaultdict(list)
    for x, y in pairs:
        by[x.family].append(y.ok - x.ok)
    ids = sorted(by)
    assert len(ids) == 20
    n = np.array([len(by[i]) for i in ids])
    d = np.array([sum(by[i]) for i in ids])
    ix = np.random.default_rng(53071).integers(0, len(ids), (50000, len(ids)))
    change = 100 * d[ix].sum(1) / n[ix].sum(1)
    omit = 100 * (d.sum() - d) / (n.sum() - n)
    result = dict(
        n_families=len(ids),
        net={k: int(v) for k, v in zip(ids, d)},
        samples=len(ix),
        seed=53071,
        interval_pp=np.quantile(change, [0.025, 0.975]).tolist(),
        omit_one_range_pp=[float(omit.min()), float(omit.max())],
        improving=int((d > 0).sum()),
        regressing=int((d < 0).sum()),
    )
    return result


def alignment(pairs):
    """Both answers correct on reversed observations of one condition."""
    bins = defaultdict(list)
    for a, b in pairs:
        assert a.panel == "hold_logic"
        template, role, want, observed = a.uid.rsplit("_", 3)
        assert role in ("yes", "no") and (role == "yes") == bool(a.required)
        name = (template, want)
        bins[name].append((a, b))
    assert len(bins) == 240
    counts = [Counter(), Counter()]
    for group in bins.values():
        assert len(group) == 2 and sum(a.required for a, b in group) == 1
        for k in (0, 1):
            x, y = sorted([pair[k] for pair in group], key=lambda v: -v.required)
            counts[k]["both_usable"] += x.ok and y.ok
            counts[k]["both_call"] += bool(x.received) and bool(y.received)
            counts[k]["both_quiet"] += not (x.received or y.received)
            counts[k]["right_polarity"] += bool(x.received) and not y.received
            counts[k]["reversed"] += bool(y.received) and not x.received
    return counts


def sessions(name, device, split="new"):
    d = get(OUT / f"sessions-{device}-{name}--{split}.json")
    assert (
        d["tags"]["prompts"] == identity(specification(split))
        and d["tags"]["device"] == device
    )
    for k, sha in d["files"].items():
        assert sha == digest(WORK / "session" / device / split / name / k)
    out = []
    for uid, r in sorted(d["sessions"].items()):
        t = r["trace"]
        assert len(t) > 0
        reply_hash = hashlib.sha256(
            json.dumps([v["sha256"] for v in t]).encode()
        ).hexdigest()
        out.append(
            Decision(
                uid,
                split,
                r["family"],
                r["mode"],
                -1,
                sum(v["count"] for v in t),
                t[0]["decision"],
                r["result"],
                r["result"],
                reply_hash,
                sum(v["tokens"] for v in t),
            )
        )
    return out


def compare(name, device, panels, base="base", interval=False):
    all_rows = []
    details = {}
    for panel in panels:
        fn = (
            (lambda n: sessions(n, device))
            if panel == "new"
            else (lambda n: rows(n, panel, device))
        )
        pairs = list(zip(fn(base), fn(name), strict=True))
        groups = defaultdict(list)
        for x, y in pairs:
            validate(x, y)
            groups[x.group].append((x, y))
        item = dict(
            total=totals(pairs), by_group={g: totals(v) for g, v in groups.items()}
        )
        if interval:
            item["uncertainty"] = uncertainty(pairs)
        if panel == "hold_logic":
            item["pairs"] = alignment(pairs)
        if panel == "new":
            assert len(panels) == 1
        else:
            item["by_expected"] = {
                i: totals([(x, y) for x, y in pairs if x.required == i])
                for i in sorted(set(x.required for x, y in pairs))
            }
        details[panel] = item
        all_rows += pairs
    assert len(all_rows) == len({(x.panel, x.uid) for x, y in all_rows})
    report = dict(
        device=device,
        before=base,
        after=name,
        panels=details,
        total=totals(all_rows),
        decisions=[[asdict(x), asdict(y)] for x, y in all_rows],
    )
    if interval and len(panels) > 1:
        assert set(panels) == set(PANELS)
        report["uncertainty"] = uncertainty(all_rows)
    return report


def record(device, name, panels, base="base", scope="development"):
    assert scope != "confirm" or (set(panels) <= set(PANELS) or panels == ["new"])
    extra_families = (
        scope == "additional"
        and len(panels) == 1
        and panels[0]
        in (
            "hold_fields",
            "hold_role",
            "hold_name",
            "hold_follow",
            "hold_blank",
            "hold_scope",
            "hold_batch",
        )
    )
    report = compare(name, device, panels, base, scope == "confirm" or extra_families)
    r = report["total"]
    label = (
        "-".join(panels)
        if len(panels) < 4
        else hashlib.sha256(str(panels).encode()).hexdigest()[:12]
    )
    path = OUT / f"paired-{scope}-{device}-{base}-{name}--{label}.json"
    save(path, report)
    print(
        path.name,
        r["n"],
        r["before"]["ok"],
        r["after"]["ok"],
        r["win"],
        r["loss"],
        flush=True,
    )
    return report


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--panels", nargs="+", required=True)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--base", default="base")
    ap.add_argument("--scope", default="development")
    opt = ap.parse_args()
    for n in opt.names:
        record(opt.device, n, opt.panels, opt.base, opt.scope)
