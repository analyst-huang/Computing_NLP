"""Counterfactual relocation of the very same three vectors."""

import json
from .common import model_at, OUT, save, torch
from .selective import selectors, cell, spare_unit
from .round3 import direction
from .weights import Piece
from .directions import backgrounds, DEVS
from .screen import screen
from .offtarget import check


def location():
    return json.loads((OUT / "dormant.json").read_text())["activity_choice"]


def mute(m, j, name):
    v = m.model.layers[27].mlp.down_proj.weight[:, j].float()
    return [Piece(name, 27, "down", -v, torch.ones(1), column=j)]


def plans(model):
    choices = {}
    tag, b = selectors()
    j = location()
    choices["round5mute"] = mute(model, j, "quiet_mute")
    for rank, paired in [(-1, False), (128, False), (512, False), (512, True)]:
        read = direction("T", 27, "ln2", rank, per_pair=paired)
        for threshold in (0.2, 0.4):
            for strength in (24, 32):
                key = (
                    f"round5r{rank}"
                    + ("p" if paired else "")
                    + f"t{int(10*threshold)}s{strength}"
                )
                choices[key] = cell(
                    model, j, read, tag, b, strength, threshold, label=key
                )
    return choices


@torch.inference_mode()
def why(m):
    """Activate before/after a direct interruption of gate and up reads."""
    bg = backgrounds()
    b = m.model.layers[27].mlp
    h = bg[(27, "ln2")].float()
    v = backgrounds("dev")[(27, "ln2")].float()
    result = {}
    for j in (spare_unit(m), location(), 102):
        gate = b.gate_proj.weight[j].float()
        up = b.up_proj.weight[j].float()
        down = b.down_proj.weight[:, j].float()
        g = h @ gate
        u = h @ up
        a = (g[:, None] * (h * gate)).mean(0)
        d = (u[:, None] * (h * up)).mean(0)
        # Contributions to mean squared pre-activation. Rank on source only.
        energy = a / g.square().mean() + d / u.square().mean()
        order = energy.argsort(descending=True)

        def energy_profile(gate, up):
            gg = v @ gate
            uu = v @ up
            z = torch.nn.functional.silu(gg) * uu
            return dict(
                gate_mean=float(gg.mean()),
                gate_rms=float(gg.square().mean().sqrt()),
                gate_positive=float((gg > 0).float().mean()),
                up_rms=float(uu.square().mean().sqrt()),
                output_rms=float(z.square().mean().sqrt() * down.norm()),
            )

        tab = dict(
            reference=energy_profile(gate, up),
            coors=order[:16].tolist(),
            top16_activation_rms=h[:, order[:16]].square().mean(0).sqrt().tolist(),
            gamma=b.gate_proj.weight.new_tensor([]).tolist(),
        )
        tab["gamma"] = (
            m.model.layers[27]
            .post_attention_layernorm.weight[order[:16]]
            .float()
            .tolist()
        )
        gen = torch.Generator().manual_seed(11807)
        for k in (1, 4, 16, 64):
            mask = torch.ones(2048)
            mask[order[:k]] = 0.0
            matched = torch.ones(2048)
            matched[torch.randperm(2048, generator=gen)[:k]] = 0.0
            tab[k] = dict(
                remove=energy_profile(gate * mask, up * mask),
                gate_only=energy_profile(gate * mask, up),
                up_only=energy_profile(gate, up * mask),
                restore_only=energy_profile(gate * (1 - mask), up * (1 - mask)),
                random=energy_profile(gate * matched, up * matched),
            )
        result[j] = tab
        print(
            "read",
            j,
            "top",
            tab["coors"][:3],
            "initial",
            round(tab["reference"]["output_rms"], 3),
            "remove",
            round(tab[16]["remove"]["output_rms"], 3),
            "restore",
            round(tab[16]["restore_only"]["output_rms"], 3),
            flush=True,
        )
    save(OUT / "gate-reads.json", result)


if __name__ == "__main__":
    m = model_at()
    why(m)
    trials = plans(m)
    screen(m, trials, DEVS[4:], "round5-screen-T")
    check(m, "timing", "dev", trials, "round5")
