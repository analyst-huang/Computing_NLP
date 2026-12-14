"""Controlled swaps with the same service, same syntax, same token length.

Both E and P now have identical-format single-token counterfactual donors.
The new stimuli are also used for the unmodified model's cached V relays.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import torch, model_at, OUT, save
from .replay import Replay
from .cube_read import tags, labels, axes, separation
from .factorial import MASKS
from .values import prefill, from_heads, att
from .directions import stored
from .carriers import axis
from .scan import contrast
from .screen import summary
from .free import program
from .weights import variant
from .round8 import quiet


def effect(p, state, reference):
    m = summary(state, p.original)
    toward = contrast(p, state, reference, "swap")
    a = p.target
    win = state[:, 2].bool() == a
    flipped = state[:, 2] != reference[:, 2]
    E = labels(len(win))["E"] > 0
    P = labels(len(win))["P"] > 0
    m.update(
        fixed=toward["fixed"][0],
        dynamic=toward["dynamic"][0],
        changes=int(flipped.sum()),
        by_truth={
            k: int(win[mask].sum())
            for k, mask in [
                ("ep", E & P),
                ("e_notp", E & ~P),
                ("note_p", ~E & P),
                ("neither", ~E & ~P),
            ]
        },
    )
    return m


def relay(model, p, i, h, pos):
    s = stored(p.tag)
    q, k, v, mask = prefill(p, s, i)
    u = axis(model, "if-source-0", i, h, pos)
    old = s[i]["head"]
    z = v[:, h // 2, pos].float()
    idx = torch.arange(p.n)
    shifts = {"base": old}
    for key in ("response", "request", "cue", "cue_response", "both_literals"):
        donor = z[idx ^ MASKS[key]]
        line = ((donor - z) @ u)[:, None] * u
        for label, replacement in [
            ("whole", donor),
            ("axis", z + line),
            ("rest", donor - line),
        ]:
            val = v.clone()
            val[:, h // 2, pos] = replacement.to(v)
            current = att(q, k, val, mask)
            b = old.clone()
            b[:, h] = current[:, h]
            shifts[key + "_" + label] = b
    trial = from_heads(p, s, i, torch.stack(list(shifts.values())))
    assert torch.equal(trial[0], p.original)
    scores = {key: effect(p, r, p.original) for key, r in zip(shifts, trial)}
    return dict(
        layer=i,
        head=h,
        position=pos,
        alignment=separation(z @ u),
        span=axes(z @ u)["E"].item(),
        scores=scores,
    )


def installed(model, p, ops):
    # The product only changes the gate/up rows and down columns of two cells.
    layers = {x.layer for x in ops}
    assert len(layers) == 1 and len(ops) == 6
    (i,) = layers
    c = quiet(i)
    assert set(o.row for o in ops if o.op == "gate") == set(c)
    prefix = stored(p.tag)[i]
    mlp = model.model.layers[i].mlp
    x = prefix["ln2"]
    u = mlp.up_proj(x)[:, c].float()
    g = mlp.gate_proj(x)[:, c].float()
    assert torch.equal(u[:, 0], u[:, 1])
    read = torch.stack(
        [u[:, 0], (g[:, 0] - g[:, 1]) / 2, (g[:, 0] + g[:, 1]) / 2], dim=1
    )
    idx = torch.arange(p.n)
    interventions = {"restore": read, "edited": read}
    for kind, move in [*MASKS.items(), ("service", 0)]:
        donor = read[(idx + 8) % p.n] if kind == "service" else read[idx ^ move]
        for name, dims in (
            ("E", [0]),
            ("P", [1]),
            ("offset", [2]),
            ("EP", [0, 1]),
            ("all", [0, 1, 2]),
        ):
            z = read.clone()
            z[:, dims] = donor[:, dims]
            interventions[f"{kind}_{name}"] = z
    result = {}
    keys = list(interventions)
    original = p.run(start=i, x=prefix["pre"][None])
    reference = p.stats(original)[0]
    for start in range(0, len(keys), 10):
        subset = keys[start : start + 10]
        values = torch.stack([interventions[key] for key in subset])

        def modify(layer, key, states):
            if layer != i:
                return states
            r = states.clone()
            if key == "up":
                r[:, :, c] = values[:, :, :1].to(r)
            if key == "gate":
                d = values[:, :, 1]
                b = values[:, :, 2]
                r[:, :, c] = torch.stack([b + d, b - d], 2).to(r)
            if key == "mlp" and start == 0:
                r[0] = prefix["mlp"]
            return r

        actual = p.run(
            modify, start=i, x=prefix["pre"][None].expand(len(subset), -1, -1)
        )
        if not start:
            assert torch.equal(actual[0], p.reference)
            assert torch.equal(actual[1], original[0])
        for key, record in zip(subset, p.stats(actual)):
            result[key] = effect(p, record, reference)
    return dict(
        scores=result,
        gate=separation(read[:, 1]),
        up=separation(read[:, 0]),
        gate_offset=separation(read[:, 2]),
        read=read.tolist(),
        original_exact=True,
        program_exact=True,
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--routes", action="store_true")
    ap.add_argument("--names", nargs="+", default=["round8i17b512bguardx4"])
    opt = ap.parse_args()
    m = model_at()
    if opt.routes:
        summary = {}
        for tag in tags("dev"):
            p = Replay(m, tag)
            t = perf_counter()
            results = {}
            for i, h, pos in ((17, 1, -11), (18, 15, -11), (19, 6, -5)):
                r = relay(m, p, i, h, pos)
                results[f"{i}.{h}"] = r
                print(
                    tag,
                    i,
                    h,
                    round(perf_counter() - t, 1),
                    [
                        round(r["scores"][a]["fixed"], 2)
                        for a in (
                            "response_whole",
                            "response_axis",
                            "cue_whole",
                            "cue_axis",
                        )
                    ],
                    flush=True,
                )
            summary[tag] = results
            save(OUT / "cube-relay.json", summary)
    for name in opt.names:
        all_tags = {}
        ops = program(m, name)
        with variant(m, ops):
            t = perf_counter()
            for tag in tags("dev"):
                p = Replay(m, tag)
                z = installed(m, p, ops)
                all_tags[tag] = z
                print(
                    name,
                    tag,
                    round(perf_counter() - t, 1),
                    [
                        z["scores"][k]["ok"]
                        for k in (
                            "restore",
                            "edited",
                            "response_E",
                            "response_P",
                            "cue_E",
                            "cue_P",
                            "cue_response_EP",
                        )
                    ],
                    flush=True,
                )
                save(OUT / f"cube-test-{name}.json", all_tags)


if __name__ == "__main__":
    main()
