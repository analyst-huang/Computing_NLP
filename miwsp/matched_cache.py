"""Verify the effect of lost argmaxes in the full-prefix diagnostic.

For the independent confirmation runs, keep every discrepancy plus a
fixed one-in-eight sample of the rest. Work only on the observed common
prefix, with actual sibling tokens and original batch shapes. Preserve
the first, uncached report separately. In the combined analysis only
disagreements are replaced, so the matched control can estimate the
cost of treating equal endpoints as equal attributions.
"""

from collections import Counter, defaultdict
from argparse import ArgumentParser
from time import perf_counter
from hashlib import sha256
import numpy as np
from wsp.probe import encode
from .common import WORK, OUT, RELEASE, torch, model_at, digest, save
from .cache_attribution import replay
from .free import cases, fingerprint
from .branches import Program, responses, analyze, diverge
from .weights import read
from .summary import get
from .release_program import configuration
from .freeze import verify
from .stimuli import resources


def control(panel, uid):
    key = f"kv_check_v1/{panel}/{uid}".encode()
    return int.from_bytes(sha256(key).digest()[:8], "big") % 8 == 0


def select(panel, item):
    return not item["matches"] or control(panel, item["uid"])


def tokens(d, r):
    old, new = r["old"], r["updated"]

    def side(k):
        v = int(d[k][0])
        return "base" if v == old else "mi" if v == new else "other"

    return side("0") + "-" + side(str(2 ** len(r["allocation"]) - 1))


def revised(panel, initial, recomputed):
    tags = initial["tags"]
    items = initial["items"]
    assert len(items) == initial["n"] and len({r["uid"] for r in items}) == len(items)
    if not items:
        assert not recomputed
        return dict(panel=panel, n=0, audited=0, corrected=0)
    old = {k: np.asarray(v) for k, v in initial["scores"].items()}
    before = analyze(tags, [dict(r) for r in items], old)
    assert before == initial["summary"]
    checked = [dict(r) for r in items if select(panel, r)]
    assert [r["uid"] for r in checked] == list(recomputed)
    new = {k: v.copy() for k, v in old.items()}
    summary = {}
    if checked:
        full = {k: np.asarray([recomputed[r["uid"]][k] for r in checked]) for k in old}
        summary = analyze(tags, checked, full)
        assert summary["all"]["matched"] == len(checked)
    lookup = {r["uid"]: r for r in checked}
    groups = defaultdict(list)
    for j, t in enumerate(items):
        uid = t["uid"]
        if uid not in lookup:
            continue
        fresh = lookup[uid]
        diffs = {n: fresh["allocation"][n] - t["allocation"][n] for n in tags}
        before = {k: v[j] for k, v in old.items()}
        relative = {
            k: int(int(v[0]) != int(before[k][0])) for k, v in recomputed[uid].items()
        }
        leaders = [max(v["allocation"], key=v["allocation"].get) for v in (t, fresh)]
        group = "matched_control" if t["matches"] else "mismatch"
        groups[group].append(
            dict(
                uid=uid,
                win=t["win"],
                original=tokens(before, t),
                absolute=sum(abs(v) for v in diffs.values()),
                by=diffs,
                leaders=leaders,
                flips=sum(v for k, v in relative.items() if k.isnumeric()),
                last=relative["last"],
                earlier=relative["earlier"],
            )
        )
        if not t["matches"]:
            for k in new:
                new[k][j] = recomputed[uid][k]

    def report(data):
        return dict(
            n=len(data),
            wins=sum(t["win"] for t in data),
            before=Counter(t["original"] for t in data),
            changed_leader=sum(a["leaders"][0] != a["leaders"][1] for a in data),
            mean_abs_sum=float(np.mean([t["absolute"] for t in data])),
            subset_flips=sum(t["flips"] for t in data),
            trials=len(data) * 2 ** len(tags),
            details=data,
        )

    modified = [dict(t) for t in items]
    final = analyze(tags, modified, new)
    assert final["all"]["matched"] == len(items)
    return dict(
        panel=panel,
        n=len(items),
        audited=len(checked),
        corrected=sum(not t["matches"] for t in items),
        entries=checked,
        summary=summary,
        comparisons={k: report(v) for k, v in groups.items()},
        combined=final,
        items=modified,
        values=recomputed,
    )


@torch.inference_mode()
def panel_record(m, p, panel):
    src = OUT / f"branches-cuda-{panel}.json"
    first = get(src)
    assert p.tags == first["tags"] and first["panel"] == panel
    origin = digest(src)
    dest = OUT / f"sequential-cuda-{panel}.json"
    focus = [q for q in first["items"] if select(panel, q)]
    all_cases = cases(panel)
    indices = {c.uid: i for i, c in enumerate(all_cases)}
    raw = [responses(who, panel, "cuda")[1] for who in ("base", "mi")]
    tk, fmt = resources()
    assert tk.pad_token_id != tk.eos_token_id
    folder = WORK / "sequential-check" / panel
    data = {}
    start = perf_counter()
    for i, q in enumerate(focus):
        j = indices[q["uid"]]
        row = dict(q, pad=tk.pad_token_id)
        x, y = [r[j] for r in raw]
        assert diverge(x, y) == (q["step"], q["old"], q["updated"])
        r = j // 4 * 4
        observed = encode(tk, [c.prompt(fmt) for c in all_cases[r : r + 4]], m.device)
        length = q["step"] + 1
        inputs = []
        for responses_ in raw:
            ys = [a[:length] for a in responses_[r : r + 4]]
            inputs.append(
                torch.tensor(
                    [a + [tk.pad_token_id] * (length - len(a)) for a in ys],
                    device=m.device,
                )
            )
        file = folder / f"{j}.json"
        prev = dict(path=origin, uid=q["uid"], width=observed.input_ids.shape[1])
        if file.exists():
            cached = get(file)
            assert cached["inputs"] == prev
            scores = cached["scores"]
        else:
            scores = replay(m, p, observed, inputs, row, j % 4)
            save(file, dict(inputs=prev, scores=scores))
        data[q["uid"]] = scores
        if i % 4 == 0 or i + 1 == len(focus):
            print(
                panel, i + 1, len(focus), round(perf_counter() - start, 2), flush=True
            )
    report = dict(source=origin, **revised(panel, first, data))
    if dest.exists():
        assert get(dest) == report
    else:
        save(dest, report)
    print(panel, first["n"], report["audited"], report["corrected"], flush=True)


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    a = ap.parse_args()
    verify()
    cfg = configuration()
    m = model_at(device="cuda")
    old = fingerprint(m)
    p = Program(m, {name: read(RELEASE / name) for name in cfg["components"]})
    with p.changed(p.all):
        assert (
            fingerprint(m) == get(RELEASE / "compiled.json")["variants"]["mi"]["sha256"]
        )
    for name in a.panels:
        assert name in cfg["confirmation"]["mi"]
        panel_record(m, p, name)
        assert fingerprint(m) == old
    verify()


if __name__ == "__main__":
    main()
