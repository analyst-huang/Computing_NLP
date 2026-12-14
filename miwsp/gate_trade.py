"""What actually changes when only the extra two gate inputs move?

Recount at previously generated sentence ends. Separate the cases with
a real one-token counterfactual from controls with sham substitutions.
The matched cohort is always fixed using the original nine-part reply.
"""

import json
import torch
from .common import OUT, save, digest
from .scope_handoff import groups, load, audit
from .echo_turn import END


def compare(code):
    file = OUT / f"joined-handoff-{code}.json"
    a = json.loads(file.read_text())
    d = load(code)
    assert a["input"] == d["stimuli"] and a["src_model"] == d["model"]
    scores = {name: torch.tensor(val) for name, val in a["values"].items()}
    check = audit(scores, d, code)
    assert check["match"] == a["match"]
    assert all(v == a["by"][k] for k, v in check["by"].items())
    delta = torch.tensor(a["increment"])
    records = d["records"]
    assert delta.shape == (len(records), 2)
    pred = {k: t[:, 1].long() for k, t in scores.items()}
    orig = pred["original"]
    valid = (orig == d["end"][:, 1]) & (
        orig == torch.tensor([r["nxt"] for r in records])
    )
    owned = torch.tensor([not r["donor"] for r in records])
    ix = torch.arange(len(records))
    if code == "single":
        target = ix.clone()
        for j, r in enumerate(records):
            if r["donor"]:
                assert not records[j - 1]["donor"] and r["uid"] == records[j - 1]["uid"]
                target[j - 1], target[j] = j, j - 1
        donors = {"transfer_permission": target}
    else:
        two = torch.tensor([r["kind"] == "two" for r in records])
        donors = {f"transfer_{i}": torch.where(two, ix ^ i, ix) for i in (1, 2, 3)}
    eligible = next(iter(donors.values())) != ix
    for k, target in donors.items():
        assert torch.equal(target[target], ix)
        assert torch.equal(pred[k][~eligible], pred["joinlimit"][~eligible])
    result = {}
    for name, indices in groups(d, code).items():
        if name.endswith("_replayed") or name.startswith("cross_"):
            continue
        rows = ix[indices]
        rows = rows[valid[rows] & owned[rows]]
        if not len(rows):
            continue
        assert len(rows) == a["by"][name + "_true"]["n"]

        def tab(t, choice):
            p = pred["joinlimit"][t]
            q = pred[choice][t]
            u = orig[t]
            assert torch.equal(pred["joinlimit"], pred["identity"])
            selected = p == END
            counter = q == END
            return dict(
                n=len(p),
                main_only=int((selected & ~counter).sum()),
                alternative_only=int((counter & ~selected).sum()),
                both_new=int((selected & counter & (u != END)).sum()),
                different=int((p != q).sum()),
                changed_neither_stop=int(((p != q) & ~selected & ~counter).sum()),
                gap_mae=float(
                    (scores["joinlimit"][t, 0] - scores[choice][t, 0]).abs().mean()
                ),
            )

        all_rows = {
            k: tab(rows, k)
            for k in ("original", "denysafe", "only_0", "only_1", "reflect", "twice")
        }
        real = rows[eligible[rows]]
        increments = {}
        if len(real):
            for key, peer in donors.items():
                t = peer[real]
                assert (~owned[t]).all()
                shift = delta[t] - delta[real]
                increments[key] = dict(
                    **tab(real, key),
                    mean=shift.mean(0).tolist(),
                    abs_mean=shift.abs().mean(0).tolist(),
                )
        result[name] = dict(
            n=len(rows),
            has_pair=len(real),
            preactivation_mean=delta[rows].mean(0).tolist(),
            preactivation_sd=delta[rows].std(0, correction=0).tolist(),
            alternatives=all_rows,
            paired=increments,
        )
    return dict(input=digest(file), matched=a["match"], groups=result)


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(
        OUT / "gate-trade.json",
        {code: compare(code) for code in ("single", "multiple")},
    )
