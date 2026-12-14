"""Where does a change in the tool-opening margin come from?

Hold the original runner-up token and RMS denominator fixed. Differences in
the residual stream then telescope by block. The remainder is the effect of
final normalization, BF16 rounding, and possible changes in the runner-up.
This is a descriptive decomposition of paired ordinary forward passes.
"""

import argparse
import json
from pathlib import Path

from .trace import trace_cases, capture, rows
from .probe import EVIDENCE, WORK, CALL_ID, torch, load_model
from .checkpoint import read_patch


def partitions(base):
    positive = rows(base, ["xpositive", "xmulti"])
    negative = rows(base, ["xnegative"])
    calls = base["first"].eq(CALL_ID)
    return {
        "available": rows(base, ["direct", "reverse", "pair", "parallel", "implicit"], 1),
        "absent": rows(base, ["swap_tool", "swap_query", "change", "missing"], 1),
        "post_tool_pending": rows(base, ["next"], 1),
        "post_tool_done": rows(base, ["finished"], 1),
        "chat": rows(base, ["chat"], 1),
        "xlam_positive": positive,
        "xlam_negative": negative,
        "xlam_false_alarms": negative & calls,
        "xlam_correct_calls_at_start": positive & calls,
        "xlam_missed_starts": positive & ~calls,
        "xlam_correct_abstentions": negative & ~calls,
    }


@torch.inference_mode()
def decompose(base, edit, model, patch):
    assert base["uid"] == edit["uid"] and torch.equal(base["tokens"], edit["tokens"])
    specs, bank = read_patch(patch)
    main = min(s["layer"] for s in specs)
    if main:
        assert torch.equal(base["res"][:, :main], edit["res"][:, :main])
    assert torch.equal(base["embedding"], edit["embedding"])
    coeff = base["unembed"].float() - model.lm_head.weight[base["alternatives"][:, 0]].cpu().float()
    coeff *= base["gamma"].float()
    h, h1 = base["res"].float(), edit["res"].float()
    mid, mid1 = base["mid"].float(), edit["mid"].float()
    r = (h[:, -1, :].square().mean(-1) + 1e-6).sqrt()
    coeff /= r[:, None]
    direct = torch.einsum("bld,bd->bl", h1 - h, coeff)
    intra = torch.einsum("bld,bd->bl", mid1 - mid, coeff)
    mlp = direct - intra
    attention = intra - torch.nn.functional.pad(direct[:, :-1], (1, 0))
    assert torch.allclose((mlp + attention).sum(-1), direct[:, -1], atol=1e-4, rtol=1e-4)
    delta = edit["margin"] - base["margin"]
    residual = delta - direct[:, -1]
    gates = {}
    for spec in specs:
        if spec["op"] == "replace" and spec["matrix"] == "down":
            from .neurons import original

            j, i = spec["layer"], spec["column"]
            old_w = original(j, "mlp.down_proj")[:, i].float()
            w = model.model.layers[j].mlp.down_proj.weight[:, i].float().cpu()
            before = base["z"][:, j, i].float()
            after = edit["z"][:, j, i].float()
            diff = after[:, None] * w - before[:, None] * old_w
            gates[spec["name"]] = dict(
                firing=after, actual_change_norm=diff.norm(dim=1), direct=(diff * coeff).sum(1)
            )
        if spec["op"] == "mlp":
            a, b = bank[spec["name"]]
            z = edit["z"][:, spec["layer"]].float()
            key = z @ b
            gates[spec["name"]] = dict(
                firing=key,
                ideal_magnitude=spec["scale"] * key * a.norm(),
                direct=spec["scale"] * key * (coeff @ a),
            )
    output = {}
    for name, ix in partitions(base).items():
        if not ix.any():
            continue
        output[name] = dict(
            n=int(ix.sum()),
            first_before=int((ix & base["first"].eq(CALL_ID)).sum()),
            first_after=int((ix & edit["first"].eq(CALL_ID)).sum()),
            margin_before=float(base["margin"][ix].mean()),
            margin_after=float(edit["margin"][ix].mean()),
            margin_shift=float(delta[ix].mean()),
            remainder=float(residual[ix].mean()),
            cumulative=direct[ix].mean(0).tolist(),
            attention=attention[ix].mean(0).tolist(),
            mlp=mlp[ix].mean(0).tolist(),
            gates={
                g: {
                    k: dict(mean=float(v[ix].mean()), sd=float(v[ix].std(unbiased=False)))
                    for k, v in stats.items()
                }
                for g, stats in gates.items()
            },
        )
    return output


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("patch", type=Path)
    ap.add_argument("checkpoint", type=Path)
    args = ap.parse_args()
    model, tok = load_model(args.checkpoint)
    ref = torch.load(WORK / "trace-base.pt", weights_only=True, map_location="cpu")
    data = capture(model, tok, trace_cases())
    results = decompose(ref, data, model, args.patch)
    (EVIDENCE / f"propagation-{args.name}.json").write_text(json.dumps(results, indent=2) + "\n")
    for label, r in results.items():
        print(label, r["first_before"], r["first_after"], round(r["margin_shift"], 3))
