"""Summaries of paired delayed comparisons without weighting by an outcome."""

import json
from .common import OUT, save, torch
from .echo_transport import aggregate


def summarize(paths):
    rows = [json.loads((OUT / (p + ".json")).read_text()) for p in paths]
    assert all(set(r["actual"]) == set(rows[0]["actual"]) for r in rows)
    values = {
        k: torch.cat([torch.tensor(r["actual"][k]) for r in rows])
        for k in rows[0]["actual"]
    }
    assert values["own"].shape[0] == 384
    assert torch.equal(values["partner"], values["all"])
    assert torch.equal(values["recover_all"], values["own"])
    result = aggregate(values)
    slices = {}
    for name in rows[0].get("slices", {}):

        def merge(field):
            return torch.cat([torch.tensor(d["slices"][name][field]) for d in rows])

        pred = merge("computed")
        actual = merge("observed")
        slices[name] = dict(
            n=len(pred),
            cancellation=sum(d["slices"][name]["displacement_unequal"] for d in rows),
            rms=float(actual.square().mean().sqrt()),
            mae=float((actual - pred).abs().mean()),
            corr=float(torch.corrcoef(torch.stack([pred, actual]))[0, 1]),
            fraction=float(
                merge("size").square().sum() / merge("delta").square().sum()
            ),
        )
    return dict(sources=paths, summary=result, slices=slices), values


def vocabulary():
    names = ("null", "center", "swap", "observed", "before")
    axes = json.loads((OUT / "echo-axes-0123-012345.json").read_text())
    results = {}
    for name in names:
        z = axes[name + "_soft512"]["read"]
        a = {}
        for mode in ("all", "base", "remove", "partner"):
            g = [z[f"dev{j}_{mode}"] for j in range(6)]
            a[mode] = {k: sum(x[k] for x in g) for k in ("pair", "neg_hit", "false")}
            for k in ("yes", "no"):
                a[mode][k] = sum(v[k]["mu"] for v in g) / 6
        results[name] = a
    return results


def record():
    combined = {}
    ref = {}
    for name, paths in [
        ("layers", [f"echo-kv-dev-{j}-3-layers" for j in range(4)]),
        ("groups", [f"echo-kv-dev-{j}-3-19values-18values-20keys" for j in range(4)]),
        ("factors", [f"echo-factor-{j}-3" for j in range(4)]),
    ]:
        r, x = summarize(paths)
        for k, val in x.items():
            if k in ref:
                assert torch.equal(ref[k], val), k
            ref[k] = val
        combined[name] = r
    for x, y in [("values19.0", "v19_full"), ("values18.6", "v18_full")]:
        assert torch.equal(ref[x], ref[y])
        assert torch.equal(ref["recover_" + x], ref["recover_" + y])
    from .echo_turn import END

    outcomes = {}
    for prefix in ("", "recover_"):
        orig = ref["partner" if prefix else "own"][:, 1]
        full = ref[prefix + "joint_full"][:, 1]
        truth = full == END
        change = (orig == END) != truth
        for test in ("add", "actual", "remainder", "reverse", "shuffle", "remove"):
            k = prefix + "joint_" + test
            pred = ref[k][:, 1]
            taken = (orig == END) != (pred == END)
            outcomes[k] = dict(
                same_top=int((full == pred).sum()),
                same_end=int((truth == (pred == END)).sum()),
                common=int((change & taken).sum()),
                only_full=int((change & ~taken).sum()),
                only_factor=int((taken & ~change).sum()),
                changed_top=int((pred != orig).sum()),
            )
    combined["overlap"] = outcomes
    combined["fixed_probe"] = vocabulary()
    save(OUT / "echo-carriers.json", combined)
    for k, v in aggregate(ref).items():
        print(
            k,
            v["hit"],
            v["wrong"],
            round(v["read"], 3),
            round(v["margin"], 3),
            v["flips"],
        )
    print(combined["factors"]["slices"])


if __name__ == "__main__":
    record()
