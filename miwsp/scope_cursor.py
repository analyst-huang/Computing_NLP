"""Factor T0 permission into pre-last-block and final MLP causes.

Prompt pairs are held at their own pre-MLP states, swapping only actual
weights. Thus a cross uses earlier influence only via the residual before
the final MLP. Later contributions are exact for this CPU replay, with
the GPU prefill and actual natural-generation agreement reported separately.
"""

from contextlib import nullcontext
from .common import WORK, OUT, torch, digest, save, model_at
from .consent_axes import stored
from .weights import read, variant
from .offtarget import measure
from .echo_turn import BEGIN
from .free import fingerprint
from .summary import rows
from .consent_pair import location

TAG = "stage-both36"


def parts():
    ops = read(WORK / "plans" / TAG)
    pieces = {}
    counts = dict(round6=3, argx=3, goalstop=6, next=6, blank=6)
    for h, n in counts.items():
        p = [op for op in ops if op.layer == 27 and op.label.startswith(h)]
        assert len(p) == n
        pieces[h] = p
    assert sum(map(len, pieces.values())) == sum(p.layer == 27 for p in ops)
    return pieces


def physical(m, x, mid):
    y = m.model.norm(mid + m.model.layers[-1].mlp(x))
    return torch.cat([measure(m.lm_head(a), BEGIN) for a in y.split(48)])


def stats(a, asks):
    first = a[:, 1] == BEGIN
    return dict(
        n=len(a),
        starts=int(first.sum()),
        false_yes=int((first & ~asks).sum()),
        false_no=int((~first & asks).sum()),
        gap=float(a[:, 0].mean()),
        ok=int((first == asks).sum()),
    )


def report(d, tables, expected):
    out = {}
    groups = {"all": list(range(len(expected)))}
    if "status" not in d["meta"][0] and len(expected) == 288:
        groups.update({str(i): list(range(i, len(expected), 4)) for i in range(4)})
    else:
        for j, v in enumerate(d["meta"]):
            groups.setdefault(v["group"], []).append(j)
    for k, z in tables.items():
        out[k] = {
            name: stats(z[index], expected[index]) for name, index in groups.items()
        }
    return out


@torch.inference_mode()
def assay(m, split):
    base = fingerprint(m)
    pieces = parts()
    full = [p for g in pieces.values() for p in g]
    d = stored(split)
    a = stored(split, TAG)
    assert d["model"] == base and d["sha"] == a["sha"]
    expected = torch.tensor([r["calls"] > 0 for r in d["meta"]])
    arms = {}
    exact = {}
    data = rows(TAG, "two_permissions" if split == "dev" else split, "cuda")
    assert [r["uid"] for r in a["meta"]] == [r.uid for r in data]
    for off, pool in (("clean", d), ("early", a)):
        x, mid = [pool[k][:, 0].contiguous() for k in ("x27", "mid")]
        for s, ops in (
            ("none", []),
            ("all", full),
            ("advance", pieces["next"]),
            ("except", [op for op in full if not op.label.startswith("next")]),
        ):
            with variant(m, ops) if ops else nullcontext():
                scores = physical(m, x, mid)
            arms[off + "_" + s] = scores
            if (off, s) in (("clean", "none"), ("early", "all")):
                exact[off] = dict(
                    token=int((scores[:, 1] == pool["start"][:, 1]).sum()),
                    decision=int(
                        (
                            (scores[:, 1] == BEGIN) == (pool["start"][:, 1] == BEGIN)
                        ).sum()
                    ),
                    free=int(
                        (
                            (scores[:, 1] == BEGIN)
                            == torch.tensor(
                                [
                                    r.first
                                    for r in rows(
                                        "base" if off == "clean" else TAG,
                                        "two_permissions" if split == "dev" else split,
                                        "cuda",
                                    )
                                ]
                            )
                        ).sum()
                    ),
                )
    assert fingerprint(m) == base
    result = report(d, arms, expected)
    print(split, exact, flush=True)
    save(
        OUT / f"scope-cursor-{split}.json",
        dict(
            stimuli=d["sha"],
            match=exact,
            arms=result,
            inputs=[digest(location(split, k, "cuda")) for k in ("base", TAG)],
            scores={k: v.tolist() for k, v in arms.items()},
        ),
    )
    for k, z in result.items():
        print(
            k,
            z["all"]["ok"],
            z["all"]["false_yes"],
            [u["starts"] for u in z.values()],
            flush=True,
        )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    m = model_at()
    for p in ("dev", "veto"):
        assay(m, p)
