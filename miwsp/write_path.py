"""With the L19 gate held fixed, trace a change of the two output columns.

Primary comparison uses equal-norm writes before rounding. On each prompt,
capture both trajectories, then switch a subset of downstream components
back to the other trajectory. Hold out the syntax token separately from
the best competitor. No label-dependent transformation at inference time.
"""

from time import perf_counter
from .common import OUT, WORK, model_at, save, torch
from .free import program
from .weights import variant, read
from .replay import Replay
from .directions import stored
from .initial import ELIG_DEV, OTHER

BRACE = 4913
CALL = 151657
START = 19


def observe(p, s, ops):
    cache = {}

    def keep(i, k, x):
        if k in ("mlp", "att", "post", "z"):
            cache[i, k] = x[0].clone()
        return x

    with variant(p.model, ops):
        y = p.run(keep, start=START, x=s[START]["pre"][None])[0]
    return cache, y


def measure(z, ref, other):
    good = z.argmax(-1)
    ix = torch.arange(len(good))
    pos = ix % 2 == 0
    margin = z[ix, other].float()
    out = {}
    for tag, keep in (("supported", pos), ("unsupported", ~pos)):
        diff = z[ix, other].float() - ref[ix, other].float()
        a = {
            "n": int(keep.sum()),
            "open": int((good[keep] == CALL).sum()),
            "raw": int((good[keep] == BRACE).sum()),
            "changed": int((good[keep] != ref.argmax(-1)[keep]).sum()),
            "move_ref": float(diff[keep].mean()),
        }
        for k, idx in (("vs_call", CALL), ("vs_json", BRACE)):
            alt = ref[:, idx].float()
            new = z[:, idx].float()
            d = diff - (new - alt)
            a[k] = dict(
                delta=float(d[keep].mean()), margin=float((margin - new)[keep].mean())
            )
        out[tag] = a
    return out


def test(p, s, old, new):
    before, y = observe(p, s, old)
    after, z = observe(p, s, new)
    assert torch.equal(before[19, "z"], after[19, "z"])
    other = y.clone()
    other[:, (CALL, BRACE)] = -torch.inf
    other = other.argmax(-1)
    # Exact original -> old -> new as context, plus noising / restoration.
    results = {
        name: measure(w, y, other)
        for name, w in (("base", p.reference), ("old", y), ("new", z))
    }
    nodes = {(j, k) for j in range(20, 28) for k in ("att", "mlp")}
    groups = {
        "none": set(),
        "all": nodes,
        "att": {u for u in nodes if u[1] == "att"},
        "mlp": {u for u in nodes if u[1] == "mlp"},
    }
    for i, k in sorted(nodes):
        groups[f"{k}{i}"] = {(i, k)}
    for layer in (21, 23, 25):
        groups[f"through{layer}"] = {u for u in nodes if u[0] <= layer}
        groups[f"after{layer}"] = {u for u in nodes if u[0] > layer}
    # Direction names specify the sender at 19, then downstream overrides.
    for src, goal, tag, identity in [
        (after, before, "new_clamp_old", z),
        (before, after, "old_restore_new", y),
    ]:
        names = list(groups)
        for j in range(0, len(names), 8):
            batch = names[j : j + 8]

            def swap(i, k, v):
                if (i, k) not in nodes:
                    return v
                out = v.clone()
                for a, t in enumerate(batch):
                    if (i, k) in groups[t]:
                        out[a] = goal[i, k]
                return out

            h = src[19, "post"][None].expand(len(batch), -1, -1)
            logits = p.run(swap, start=20, x=h)
            for w, name in zip(logits, batch):
                if name == "none":
                    assert torch.equal(w, identity)
                results[tag + "_" + name] = measure(w, y, other)

    # Undoing the only changed write in the second model must recover
    # every vocabulary score of the first one.
    def repair(i, k, h):
        return before[19, "mlp"][None] if (i, k) == (19, "mlp") else h

    with variant(p.model, new):
        restore = p.run(repair, start=19, x=s[19]["pre"][None])
        assert torch.equal(restore[0], y)
    return dict(probe=results, identical_reads=True, full_recovery=True)


@torch.inference_mode()
def main():
    m = model_at()
    old = read(WORK / "plans/stage-adapt")
    new = read(WORK / "plans/stage-less")
    # Verify the previously staged literal matrices rather than assuming
    # that two implementations label the unchanged vectors identically.
    tags = ELIG_DEV + OTHER
    a = m.model.layers[19].mlp
    c = [519, 2143]

    def rows(ops):
        with variant(m, ops):
            return [
                x.clone()
                for x in (
                    a.gate_proj.weight[c],
                    a.up_proj.weight[c],
                    a.down_proj.weight[:, c],
                )
            ]

    r, t = rows(old), rows(new)
    audit = {}
    for stored_rows, name in (
        (r, "adapt19cr512pt60x4"),
        (r, "reply19oldx4"),
        (t, "reply19allx4"),
    ):
        current = rows(program(m, name))
        audit[name] = [
            (int(u.ne(v).sum()), float((u.float() - v.float()).abs().max()))
            for u, v in zip(stored_rows, current)
        ]
    print("staging", audit, flush=True)
    for name in ("adapt19cr512pt60x4", "reply19allx4"):
        assert all(n == 0 for n, d in audit[name])
    assert all(torch.equal(u, v) for u, v in zip(r[:2], t[:2]))
    v, w = [x[2][:, 0].float() for x in (r, t)]
    out = dict(
        audit=audit,
        norms=[float(v.norm()), float(w.norm())],
        cosine=float(v @ w / v.norm() / w.norm()),
        panels={},
    )
    start = perf_counter()
    for tag in tags:
        data = test(Replay(m, tag), stored(tag), old, new)
        out["panels"][tag] = data
        save(OUT / "write-path.json", out)
        print(
            tag,
            round(perf_counter() - start, 1),
            [
                data["probe"][k]["unsupported"]["raw"]
                for k in (
                    "old",
                    "new",
                    "new_clamp_old_all",
                    "new_clamp_old_att",
                    "new_clamp_old_mlp",
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
