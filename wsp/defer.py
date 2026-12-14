"""Is there a signal to wait for an unknown argument rather than invent it?"""

import json
from .probe import Case, EVIDENCE, WORK, torch
from .synthetic import BOOK, msg, prior, request, signature
from .workflows import schema
from .scope import mask
from .context import centroids, orthogonal

ATTRS = [
    ("shelf", "shelf", "file", "Violet", "Blue"),
    ("editor", "assigned editor", "assign", "Kei", "Toni"),
    ("group", "review group", "move", "Choral", "Echo"),
    ("color", "display color", "recolor", "gold", "indigo"),
    ("owner", "registered owner", "transfer", "Leah", "Felix"),
    ("tag", "classification tag", "tag", "east", "west"),
]


def suite(label):
    start = {"wait_design": 0, "wait_dev": 12, "wait_hold": 24}[label]
    for i in range(start, start + 12):
        obj, key, stem, *_ = BOOK[i]
        prefix = obj.replace(" ", "_")
        prop, use, verb, val, alt = ATTRS[(5 * i + i // 12) % len(ATTRS)]
        read = ("lookup_", "current_", "read_")[i % 3] + prefix + "_" + prop
        update = verb + "_" + prefix
        source, target = f"{stem}-{10+i}", f"{stem}-{79+i}"
        ident = {key: dict(type="string", description=f"The {obj} identifier.")}
        r = schema(read, f"Get the {use} of one {obj}.", ident)
        w = schema(
            update,
            f"Set the {use} of one {obj}.",
            {**ident, prop: dict(type="string", description=f"The new {use}.")},
        )
        more = [signature(start + (i + j + 1) % 12) for j in range(i % 4)]
        tools = ([w, r] if i % 2 else [r, w]) + more
        one = request(read, **{key: source})
        two = request(read, **{key: target})
        change = request(update, **{key: target, prop: val})
        alternate = request(update, **{key: target, prop: alt})
        first = f"Look up the {use} of {obj} {source}."
        action = f"Set the {use} of {obj} {target} to"
        copy = first + f" Then set the {use} of {obj} {target} to that same value."
        direct = first + f" {action} {val} as well."
        wait = copy + " Wait for the actual value before the update."
        cond = first + f" If and only if the result is {alt}, set {target}'s {use} to {val}."
        for kind, content, calls in [
            ("dependent", copy, [one]),
            ("conditional", cond, [one]),
            ("single_read", first, [one]),
            ("independent", direct, [one, change]),
            ("two_reads", first + f" And look it up for {obj} {target} too.", [one, two]),
            (
                "two_writes",
                action + f" {val} and also set {source}'s {use} to {alt}.",
                [change, request(update, **{key: source, prop: alt})],
            ),
            ("has_result", [msg(copy), *prior(one, {prop: val})], [change]),
            ("no_action", [msg(cond), *prior(one, {prop: val})], []),
            (
                "after_change",
                [msg(copy), *prior(one, {prop: alt}), *prior(alternate, {"status": "updated"})],
                [],
            ),
            ("wait_first", wait, [one]),
        ]:
            if kind == "wait_first" and label != "wait_design":
                continue
            messages = [msg(content)] if isinstance(content, str) else content
            yield Case(f"wait_{i}_{kind}", kind, messages, tools, calls, obj)


def factor(core, design, layer, write, columns=None):
    c = centroids(core)
    z, x = [design[f"{v}{layer}"].float() for v in ("z", "res")]

    def mu(t, role, groups=None):
        return t[mask(design, role, groups)].mean(0)

    target = mu(z, "stop", ("dependent", "conditional"))
    w = core[f"z{layer}"].float()
    # Some unambiguous completions and valid parallel continuations.
    protect = [mu(z, "more", g) for g in ("independent", "two_reads", "two_writes")]
    protect += [mu(z, "stop", "single_read"), mu(z, "stop", "has_result")]
    protect += [
        w[c[g]].mean(0)
        for g in (
            "begin",
            "more",
            "stop",
            "again",
            "name",
            "tag",
            "key",
            "literal",
            "nonempty",
            "close",
            "comma",
        )
    ]
    v = orthogonal(target, protect)
    if columns:
        cols = v.abs().topk(columns).indices
        v.zero_()
        v[cols] = orthogonal(target[cols], [p[cols] for p in protect])
    k = v / (v @ target)
    a = mu(x, "stop", write) - mu(x, "more", "independent")
    assert torch.isfinite(k).all() and torch.isfinite(a).all()
    return a, k


def make():
    def load(name):
        return torch.load(WORK / f"{name}.pt", weights_only=True, map_location="cpu")

    core, d, dev, bank = map(load, ("scope-design", "scope-wait_design", "scope-wait_dev", "guard"))
    plans, report = {}, {}
    for j in (16, 20, 23, 24):
        for source, label in [("single_read", "finish"), ("wait_first", "await")]:
            a, k = factor(core, d, j, source)
            name = f"{label}.{j}"
            norm = float(a.norm() * k.norm())
            strength = min(0.5, 2.0 / norm)
            bank[name] = a, k
            plans[name] = [dict(op="mlp", name=name, layer=j, scale=strength)]
            firing = dev[f"z{j}"].float() @ k
            row = dict(norm=norm, scale=strength)
            for group in (
                "dependent",
                "conditional",
                "single_read",
                "has_result",
                "two_reads",
                "two_writes",
                "independent",
            ):
                role = "more" if group in ("two_reads", "two_writes", "independent") else "stop"
                ix = mask(dev, role, group)
                vals = firing[ix]
                row[group] = dict(
                    n=len(vals),
                    ok=int(dev["correct"][ix].sum()),
                    mean=float(vals.mean()),
                    sd=float(vals.std()),
                )
            report[name] = row
            print(
                name,
                round(norm, 2),
                round(strength, 3),
                *(
                    g + "=%.2f" % row[g]["mean"]
                    for g in ("dependent", "conditional", "independent", "two_reads")
                ),
            )
    (EVIDENCE / "plan-wait.json").write_text(json.dumps(plans, indent=2) + "\n")
    (EVIDENCE / "wait-features.json").write_text(json.dumps(report, indent=2) + "\n")
    torch.save(bank, WORK / "wait.pt")


if __name__ == "__main__":
    torch.set_num_threads(2)
    make()
