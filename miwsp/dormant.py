"""Compare weight norm with observed functional significance of a SwiGLU cell."""

from .common import model_at, OUT, torch, save
from .directions import COND, TIMING, stored
from .native import samples
from .selective import spare_unit


@torch.inference_mode()
def compute(model, count=8, destination="dormant.json"):
    b = model.model.layers[27].mlp
    groups = samples(27, "ln2")
    for key in (*COND, *TIMING, "scope-source-0", "order-source-0"):
        groups[key] = stored(key)[27]["ln2"]
    peaks, rms = [], []
    strength = b.down_proj.weight.float().norm(dim=0)
    record = {}
    for key, x in groups.items():
        pieces = []
        for item in x.bfloat16().split(384):
            y = b.act_fn(b.gate_proj(item)) * b.up_proj(item)
            pieces.append(y)
        z = torch.cat(pieces).float()
        abs_x = z.abs().amax(0) * strength
        energy = z.square().mean(0).sqrt() * strength
        peaks.append(abs_x)
        rms.append(energy)
        record[key] = (abs_x, energy)
    max_peak = torch.stack(peaks).amax(0)
    worst_rms = torch.stack(rms).amax(0)
    # All role groups must be quiet. Use worst RMS, including plain text.
    order = worst_rms.argsort()
    params = (
        strength
        * b.gate_proj.weight.float().norm(dim=1)
        * b.up_proj.weight.float().norm(dim=1)
    )
    low = spare_unit(model)
    show = [low] + order[:count].tolist() + [102, 149, 3432]
    table = {}
    for j in show:
        table[j] = dict(
            channel=j,
            param_norm_product=float(params[j]),
            observed_rms=float(worst_rms[j]),
            rms_rank=int((order == j).nonzero()[0, 0]),
            observed_peak=float(max_peak[j]),
            groups={k: [float(v[0][j]), float(v[1][j])] for k, v in record.items()},
        )
        print(
            j,
            "norm",
            round(float(params[j]), 5),
            "rms",
            round(float(worst_rms[j]), 6),
            "peak",
            round(float(max_peak[j]), 5),
            "rank",
            table[j]["rms_rank"],
            flush=True,
        )
    save(
        OUT / destination,
        dict(
            norm_choice=low,
            activity_choice=int(order[0]),
            domains=list(groups),
            channels=table,
        ),
    )


if __name__ == "__main__":
    compute(model_at())
