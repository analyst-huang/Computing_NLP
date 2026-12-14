"""External development stress readouts. No vectors are built from this data.

We check original decisions and untouched hidden states to see which
unsupported and supported requests would receive a write. This screen
can identify dangerous programs but cannot predict exact generated calls.
"""

from collections import defaultdict
from .common import ROOT, OUT, torch, save
from .bounded import patterns, response
from .lexical import definitions
from .broad_logic import cached


def original():
    p = ROOT / "wsp/work/probe/xdev-base.jsonl"
    import json

    records = list(map(json.loads, p.read_text().splitlines()))
    return records


def moments(x, delta):
    return dict(
        n=len(x),
        quarter=int((x > 0.25).sum()),
        half=int((x > 0.5).sum()),
        full=int((x > 0.9).sum()),
        neg=int((x < -0.1).sum()),
        mean=float(x.mean()),
        max=float(x.max()),
        low=float(x.min()),
        rms=float(x.square().mean().sqrt()),
        quantiles=torch.quantile(x, torch.tensor([0.1, 0.5, 0.9, 0.95, 0.99])).tolist(),
        gap=float(delta.mean()),
    )


def stats(i, programs, groups, data):
    t = data[f"{i}_ln2"].float()
    gap = data["original"][:, 0]
    report = {}
    for key, f in programs.items():
        act = response(t, f)
        report[key] = {g: moments(act[idx], gap[idx]) for g, idx in groups.items()}
    return report


def main():
    torch.set_num_threads(4)
    cases, d = cached("xdev")
    records = original()
    groups = defaultdict(list)
    call = d["original"][:, 1].eq(151657)
    for j, (c, r) in enumerate(zip(cases, records, strict=True)):
        assert c.uid == r["uid"]
        for key in (
            "all",
            "applicable" if c.calls else "wrong_tool",
            c.group,
            ("yes" if c.calls else "no") + ("_opened" if call[j] else "_closed"),
            ("yes" if c.calls else "no")
            + ("_success" if r["status"] == "ok" else "_error"),
            ("yes" if c.calls else "no") + ("_issued" if r["any"] else "_ignored"),
        ):
            groups[key].append(j)
    results = {}
    prior = patterns()
    for i in (17, 19):
        r = stats(i, {**prior[i], **definitions(i, True)}, groups, d)
        results.update(r)
        for name in (
            f"adapt{i}cr512pt60",
            f"adapt{i}br512pt60",
            f"clip{i}mixedr512t35",
            f"clip{i}exactr512t60",
        ):
            print(
                name,
                [
                    (
                        k,
                        r[name][k]["quarter"],
                        r[name][k]["n"],
                        round(r[name][k]["max"], 2),
                    )
                    for k in ("yes_opened", "no_opened", "no_closed")
                ],
                flush=True,
            )
    save(OUT / "drift-xdev-early.json", dict(n=len(cases), results=results))


if __name__ == "__main__":
    main()
