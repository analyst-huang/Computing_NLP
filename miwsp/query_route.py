"""Does writing toward the transposed 18.11 query actually use that head?

Two early cells in layer 16 send a natural Q18.11 contrast back through
its physical query rows and RMSNorm multiplier. Trace these changes with
and without the second pair in layer 19. Prefix and test cases fixed.
The 16 query-head controls prevent selecting only the expected head.
"""

from time import perf_counter
from .common import OUT, WORK, torch, save, model_at
from .weights import variant, read
from .replay import Replay
from .directions import stored
from .screen import summary
from .staging import compare


def collect(p, s, block17=False):
    data = {}

    def tap(i, k, x):
        if i == 17 and block17 and k in ("att", "mlp"):
            return s[i][k][None]
        if (i, k) in (
            (16, "mlp"),
            (17, "att"),
            (17, "mlp"),
            (18, "q"),
            (18, "head"),
            (18, "att"),
            (18, "mlp"),
            (19, "z"),
            (19, "mlp"),
        ):
            data[i, k] = x[0].clone()
        return x

    scores = p.run(tap, start=16, x=s[16]["pre"][None])
    return data, scores[0]


def path_grid(off, on, blocked, units):
    result = {"reference": {}, "edited": {(16, "mlp"): on[16, "mlp"]}}
    for kind in ("restore", "insert"):
        first = {**result["edited" if kind == "restore" else "reference"]}
        current, donor = (on, off) if kind == "restore" else (off, on)

        def add(key, values):
            result[kind + "_" + key] = {**first, **values}

        for h in range(16):
            q = current[18, "q"].clone()
            q[:, h] = donor[18, "q"][:, h]
            add("q" + str(h), {(18, "q"): q})
        for h in (10, 11):
            y = current[18, "head"].clone()
            y[:, h] = donor[18, "head"][:, h]
            add("h" + str(h), {(18, "head"): y})
        for i, k in (
            (17, "att"),
            (17, "mlp"),
            (18, "q"),
            (18, "att"),
            (18, "mlp"),
            (19, "mlp"),
        ):
            add(f"{k}_all_{i}", {(i, k): donor[i, k]})
        add("block17", {(17, k): donor[17, k] for k in ("att", "mlp")})
        z = current[19, "z"].clone()
        z[:, units] = donor[19, "z"][:, units]
        add("cells19", {(19, "z"): z})
    # Sufficiency of *only* the direct 16 -> normalized Q18.11 change,
    # excluding what is transmitted by layer 17 attention and MLP.
    q = off[18, "q"].clone()
    q[:, 11] = blocked[18, "q"][:, 11]
    result["insert_direct11"] = {(18, "q"): q}
    q2 = on[18, "q"].clone()
    q2[:, 11] = blocked[18, "q"][:, 11]
    result["bypass17_q11"] = {**result["edited"], (18, "q"): q2}
    return result


def intervene(p, s, grid, base, edited):
    names = list(grid)
    values = {}
    for k in range(0, len(names), 8):
        block = names[k : k + 8]
        states = [grid[name] for name in block]
        paths = set().union(*(d.keys() for d in states))

        def tap(i, t, v):
            if (i, t) in paths:
                return torch.stack([d.get((i, t), x) for x, d in zip(v, states)])
            return v

        logits = p.run(tap, start=16, x=s[16]["pre"][None].expand(len(states), -1, -1))
        if not k:
            assert torch.equal(logits[0], base) and torch.equal(logits[1], edited)
        for name, t in zip(block, p.stats(logits)):
            values[name] = t
    ref = values["reference"]
    contrasts = {}
    for key, v in values.items():
        # Own reference trajectory for every necessary/sufficient comparison
        cur = values["edited"] if key.startswith(("restore", "bypass")) else ref
        dif = cur[:, 0] - v[:, 0]
        z = summary(v, cur)
        z["suppression"] = float(dif[1::2].mean())
        z["excess"] = float(dif[::2].mean())
        z["absolute"] = float(dif.abs().mean())
        z["relative_to_original"] = summary(v, p.original)
        contrasts[key] = z
    return dict(
        measures=contrasts,
        actual={k: v.tolist() for k, v in values.items()},
        identity_early_on=True,
        identity_early_off=True,
    )


def energy(a, b, c):
    def dist(x, y):
        return (x - y).square().sum(-1).mean(0).sqrt().tolist()

    q = [t[18, "q"].float() for t in (a, b, c)]
    return dict(
        rms_increment=dist(q[0], q[1]),
        with_frozen17=dist(q[0], q[2]),
        remainder=dist(q[1], q[2]),
    )


def assay(m, tag, early, late):
    p = Replay(m, tag)
    s = stored(tag)
    cells = [op.row for op in late if op.op == "gate"]
    result = {}
    for name, other in (("early", []), ("joint", late)):
        with variant(m, other):
            off, base = collect(p, s)
            if name == "early":
                assert torch.equal(base, p.reference)
        with variant(m, early + other):
            on, edit = collect(p, s)
            via, _ = collect(p, s, True)
        paths = path_grid(off, on, via, cells)
        with variant(m, other):
            result[name] = intervene(p, s, paths, base, edit)
        result[name]["queries"] = energy(off, on, via)
    return result


@torch.inference_mode()
def main():
    start = perf_counter()
    m = model_at()
    ops = [
        read(WORK / "plans" / ("stage-" + name))
        for name in ("fine16", "strong", "cohesive")
    ]
    compare(ops[2], ops[0] + ops[1])
    assert {z.layer for z in ops[0]} == {16}
    assert {z.layer for z in ops[1]} == {19}
    data = {}
    for j in range(5):
        tag = f"fit-dev-{j}"
        report = assay(m, tag, *ops[:2])
        data[tag] = report
        save(OUT / "through-query.json", data)
        for mode, d in report.items():
            print(
                tag,
                mode,
                {
                    k: (v["ok"], round(v["suppression"], 3))
                    for k, v in d["measures"].items()
                    if k
                    in (
                        "reference",
                        "edited",
                        "restore_q11",
                        "insert_q11",
                        "insert_direct11",
                        "restore_cells19",
                    )
                },
                round(perf_counter() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
