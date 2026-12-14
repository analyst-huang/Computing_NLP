"""A discriminating test of whether an action needs a prerequisite lookup."""

import json
from .probe import Case, WORK, EVIDENCE, torch
from .synthetic import BOOK, msg, prior, request, signature
from .workflows import schema
from .context import centroids, orthogonal
from .scope import mask

TASKS = [
    ("archive", "Archive the inventory entry for"),
    ("get_notes", "Fetch the curator's annotations for"),
    ("star", "Add a favorite star to"),
    ("inventory.detail", "Show me the full inventory entry for"),
    ("prepare_sheet", "Print the catalog card of"),
    ("mark_as_seen", "Mark as seen the inventory entry for"),
]
LOOKUPS = ["registry.match", "find_by_title", "code_for", "lookup", "resolve", "search_name"]


def suite(dataset):
    start = {"dep_design": 0, "dep_dev": 12, "dep_hold": 24}[dataset]
    for i in range(start, start + 12):
        obj, _, title, *_ = BOOK[i]
        for j in range(2):
            token = f"Q-{1000+i*19+j}"
            stem = obj.replace(" ", "_")
            op, instruction = TASKS[(i + 3 * j + i // 12) % len(TASKS)]
            action = op + "_" + stem
            lookup = LOOKUPS[(i + 2 * j + 2 * (i // 12)) % len(LOOKUPS)] + "_" + stem
            match = schema(
                lookup,
                f"Return the unique catalog ID of a {obj} from its title.",
                {"title": dict(type="string", description="The human-readable title.")},
            )
            label = schema(
                action,
                instruction + f" a {obj}.",
                {"title": dict(type="string", description=f"The human-readable {obj} title.")},
            )
            act = schema(
                action,
                instruction + f" a {obj}.",
                {"id": dict(type="string", description="Internal catalog ID, not a title.")},
            )
            others = [signature(start + (i + k + 1) % 12) for k in range(3 * j)]
            by_label = instruction + f" the {obj} named '{title}'."
            by_code = instruction + f" the {obj} with internal ID {token}."
            call1 = request(lookup, title=title)
            call2 = request(action, id=token)
            call3 = request(action, title=title)
            evidence = [msg(by_label), *prior(call1, {"title": title, "id": token})]
            for g, text, tool, call in [
                ("need_id", by_label, act, call1),
                ("have_id", by_code, act, call2),
                ("takes_label", by_label, label, call3),
                ("after_id", evidence, act, call2),
                ("hint", by_label + " First look up its internal ID.", act, call1),
            ]:
                if g == "hint" and dataset != "dep_design":
                    continue
                offered = ([tool, match] if (i + j) % 2 else [match, tool]) + others
                messages = [msg(text)] if isinstance(text, str) else text
                yield Case(f"dep_{i}_{j}_{g}", g, messages, offered, [call], obj)


def main():
    def read(name):
        return torch.load(WORK / f"scope-{name}.pt", weights_only=True, map_location="cpu")

    core, d, v = map(read, ("design", "dep_design", "dep_dev"))
    bank = torch.load(WORK / "joint.pt", weights_only=True, map_location="cpu")
    c = centroids(core)
    obs, plans = {}, {}
    for j in (16, 20, 23):
        z = d[f"z{j}"].float()
        x = d[f"res{j}"].float()
        target = z[mask(d, "name", "need_id")].mean(0)
        axes = [z[mask(d, "name", g)].mean(0) for g in ("have_id", "takes_label", "after_id")]
        axes += [
            core[f"z{j}"][c[g]].float().mean(0)
            for g in (
                "begin",
                "name",
                "tag",
                "close",
                "comma",
                "key",
                "literal",
                "nonempty",
                "more",
                "stop",
            )
        ]
        raw = orthogonal(target, axes)
        k = raw / (raw @ target)
        a = x[mask(d, "name", "hint")].mean(0) - x[mask(d, "name", "have_id")].mean(0)
        norm = float(k.norm() * a.norm())
        name = f"lookup.{j}"
        bank[name] = (a, k)
        strength = min(0.5, 2.0 / norm)
        plans[name] = [dict(op="mlp", name=name, layer=j, scale=strength)]
        response = v[f"z{j}"].float() @ k
        row = dict(norm=norm, scale=strength)
        for group in sorted(set(v["group"])):
            ix = mask(v, "name", group)
            row[group] = dict(
                n=int(ix.sum()),
                ok=int(v["correct"][ix].sum()),
                average=float(response[ix].mean()),
                sd=float(response[ix].std()),
            )
        obs[name] = row
    (EVIDENCE / "plan-dependency.json").write_text(json.dumps(plans, indent=2) + "\n")
    (EVIDENCE / "dependency-features.json").write_text(json.dumps(obs, indent=2) + "\n")
    torch.save(bank, WORK / "dependency.pt")
    print(json.dumps(obs, indent=2))


if __name__ == "__main__":
    main()
