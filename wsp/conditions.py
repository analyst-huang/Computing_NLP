"""Factorial controls for cases where one identifier is present.

Use only the original twelve domain families for means and vectors. The
separate slot_dev slice diagnoses how completely the feature transfers.
"""

from .probe import WORK, EVIDENCE, torch
from .context import centroids, orthogonal
from .scope import mask
import json

LAYERS = (16, 20, 23)


def averages(core, slots, name):
    ans = {k: core[name][indices].float().mean(0) for k, indices in centroids(core).items()}
    for g in set(slots["group"]):
        ix = mask(slots, ("start", "abstain"), g)
        ans[g] = slots[name][ix].float().mean(0)
    return ans


def keys(core, slots, dev, layer):
    z = averages(core, slots, f"z{layer}")
    res = averages(core, slots, f"res{layer}")
    anchors = [
        "yes",
        "chat",
        "next",
        "follow",
        "finished",
        "close",
        "comma",
        "literal",
        "name",
        "key",
        "stop",
        "tag",
        "again",
        "all_required",
        "unspecified_optional",
        "supplied_optional",
    ]
    report, bank = {}, {}
    for source, write, ref in [
        ("missing_field", "missing", "direct"),
        ("advice", "swap", "direct"),
        ("inverse", "swap", "direct"),
        ("mismatch", "mismatch", "yes"),
        ("swap", "swap", "direct"),
    ]:
        m = z[source]
        raw = orthogonal(m, [z[k] for k in anchors])
        k = raw / (raw @ m)
        a = res[write] - res[ref]
        name = f"field_{source}.{layer}"
        bank[name] = (a, k)
        responses = dev[f"z{layer}"].float() @ k
        reads = {}
        for g in sorted(set(dev["group"])):
            x = responses[mask(dev, ("start", "abstain"), g)]
            reads[g] = dict(mean=float(x.mean()), sd=float(x.std()))
        report[name] = dict(
            unit_update_frobenius=float(a.norm() * k.norm()),
            novelty=float(raw.norm() / m.norm()),
            reads=reads,
        )
    return bank, report


def load(label):
    return torch.load(WORK / f"scope-{label}.pt", weights_only=True, map_location="cpu")


def main():
    torch.set_num_threads(2)
    core, slots, dev = map(load, ("design", "slot_design", "slot_dev"))
    results = {}
    for ds, d in [("slot_design", slots), ("slot_dev", dev)]:
        results[ds] = {}
        for group in sorted(set(d["group"])):
            ix = mask(d, ("start", "abstain"), group)
            results[ds][group] = {
                "n": int(ix.sum()),
                "correct": int(d["correct"][ix].sum()),
                "margin": float(d["margin"][ix].mean()),
            }
            print(ds, group, results[ds][group])
    bank = torch.load(WORK / "spare.pt", weights_only=True, map_location="cpu")
    plans = {}
    for j in LAYERS:
        extra, detail = keys(core, slots, dev, j)
        results.update(detail)
        bank.update(extra)
        for name, row in detail.items():
            print(
                name,
                round(row["unit_update_frobenius"], 2),
                " ".join(
                    f"{r[:4]} {v['mean']:+.2f}±{v['sd']:.2f}" for r, v in row["reads"].items()
                ),
            )
            if j in (16, 20):
                # Compare at ~1.25 or smaller ideal norm. No numerical search.
                scale = 0.5
                while scale * row["unit_update_frobenius"] > 1.4:
                    scale /= 2
                plans[name] = [dict(op="mlp", layer=j, name=name, scale=scale)]
    (EVIDENCE / "slot-features.json").write_text(json.dumps(results, indent=2) + "\n")
    (EVIDENCE / "plan-slots.json").write_text(json.dumps(plans, indent=2) + "\n")
    torch.save(bank, WORK / "conditions.pt")


if __name__ == "__main__":
    main()
