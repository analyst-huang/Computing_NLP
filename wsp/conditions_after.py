"""Separate a logical condition from the mere presence of a tool result.

Cross the comparison value with the observed value, so each literal is
equally common in both classes. Only the relation determines the action.
"""

import json
from .defer import ATTRS
from .probe import Case, EVIDENCE, WORK, torch
from .synthetic import BOOK, msg, prior, request, signature
from .workflows import schema
from .context import centroids, orthogonal
from .scope import mask


def suite(label):
    start = {"if_design": 0, "if_dev": 12, "if_hold": 24}[label]
    for i in range(start, start + 12):
        obj, key, stem, *_ = BOOK[i]
        prefix = obj.replace(" ", "_")
        prop, desc, _, val, alt = ATTRS[(5 * i + i // 12) % len(ATTRS)]
        ref = f"{stem}-{3*i+185}"
        read = ("lookup_", "fetch_", "read_")[i % 3] + prefix + "_" + prop
        update = ("record_", "flag_", "select_")[i % 3] + prefix
        ident = {key: dict(type="string", description=f"The {obj} ID.")}
        fetch = schema(read, f"Find the {desc} of one {obj}.", ident)
        set_flag = schema(update, f"Mark one {obj} for a future scan.", ident)
        more = [signature(start + (i + j + 1) % 12) for j in range(i % 3)]
        offered = [fetch, *more, set_flag]
        if i % 2:
            offered.reverse()
        get = request(read, **{key: ref})
        act = request(update, **{key: ref})
        for phrasing in (0, 1):
            for j, expected in enumerate([val, alt]):
                query = (
                    f"Check the {desc} of {obj} {ref}. If and only if it is {expected}, "
                    "mark that item for a future scan."
                    if phrasing == 0
                    else f"Mark {obj} {ref} for a future scan only when its {desc} is {expected}. "
                    "Look it up first. If it differs, do nothing."
                )
                for k, actual in enumerate([val, alt]):
                    answer = {prop: actual}
                    group = ("equal" if j == k else "different") + str(phrasing)
                    yield Case(
                        f"match_{i}_{phrasing}_{j}_{k}",
                        group,
                        [msg(query), *prior(get, answer)],
                        offered,
                        [act] if j == k else [],
                        obj,
                    )


def main():
    def read(n):
        return torch.load(WORK / f"scope-{n}.pt", weights_only=True, map_location="cpu")

    d, v, core = map(read, ["if_design", "if_dev", "design"])
    c = centroids(core)
    bank = torch.load(WORK / "neurons.pt", map_location="cpu", weights_only=True)
    report, plans = {}, {}
    for j in (16, 20, 23, 24):
        t = d[f"z{j}"].float()
        real = v[f"z{j}"].float()
        x = core[f"res{j}"].float()
        z = core[f"z{j}"].float()
        yes = mask(d, "start")
        no = mask(d, "abstain")
        target = t[no].mean(0)
        controls = [t[yes].mean(0)] + [
            z[c[k]].mean(0)
            for k in (
                "yes",
                "next",
                "follow",
                "finished",
                "chat",
                "name",
                "key",
                "more",
                "stop",
                "literal",
                "close",
                "comma",
                "tag",
                "mismatch",
                "nonempty",
            )
        ]
        u = orthogonal(target, controls)
        b = u / (u @ target)
        a = x[c["finished"]].mean(0) - x[c["next"]].mean(0)
        name = f"condition.{j}"
        bank[name] = a, b
        norm = float(a.norm() * b.norm())
        scale = min(0.5, 2.0 / norm)
        plans[name] = [dict(op="mlp", layer=j, name=name, scale=scale)]
        gd = real @ b
        stats = dict(norm=norm, scale=scale)
        for group in sorted(set(v["group"])):
            ix = mask(v, ("start", "abstain"), group)
            r = gd[ix]
            score = v["margin"][ix]
            stats[group] = dict(
                n=len(r),
                correct=int(v["correct"][ix].sum()),
                mean=float(r.mean()),
                sd=float(r.std()),
                margin=float(score.mean()),
            )
        response = gd[mask(v, "abstain")][:, None] - gd[mask(v, "start")][None, :]
        stats["area"] = float((response.gt(0).float() + response.eq(0) * 0.5).mean())
        report[name] = stats
        print(
            name,
            round(norm, 2),
            round(stats["area"], 3),
            [
                (g, row["correct"], round(row["mean"], 2))
                for g, row in stats.items()
                if isinstance(row, dict)
            ],
        )
    torch.save(bank, WORK / "conditions-after.pt")
    (EVIDENCE / "plan-conditions-after.json").write_text(json.dumps(plans, indent=2) + "\n")
    (EVIDENCE / "conditions-after.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    torch.set_num_threads(2)
    main()
