"""Was the delayed stop decision already wrong at t0?

Replay only the local BF16 layer-17 MLP delta on the unmodified input
at the end of the question. The earliest changed tensor is in this MLP.
Use actual independent free t1 observations in another batch. Selection
on the first complete sentence makes this a descriptive test only.
"""

import json
from .common import WORK, OUT, torch, save, model_at
from .broad_logic import cached
from .echo_real import cache, TAG
from .echo_read import reads
from .echo_turn import END
from .product_paths import output_axes
from .weights import read, variant
from .cube_read import tags
from .directions import inputs
from .free import cases


def earlier(panel):
    if panel == "cube":
        group = cases(panel)
        v = torch.cat(inputs(17, "ln2", tags("dev")))
    else:
        group, obs = cached(
            {"role": "role-dev", "shift": "shift-dev", "extra": "extra"}[panel]
        )
        v = obs["17_ln2"]
    assert len(group) == len(v)
    z = {c.uid: y for c, y in zip(group, v)}
    assert len(z) == len(group)
    return z


@torch.inference_mode()
def audit(m, panel, key="phrstopdensehigh10"):
    ids = earlier(panel)
    real = torch.load(cache(panel, "cpu"), weights_only=True)
    rows = real["rows"]
    x = torch.stack([ids[r["uid"]] for r in rows]).bfloat16()
    b = m.model.layers[17].mlp
    ref = b(x)
    with variant(m, read(WORK / "plans" / TAG)):
        delta = b(x).float() - ref.float()
    v = output_axes(m, 17)["h18_11"] * 4
    # Positive when the initial write prefers *not* calling.
    send = -delta @ v / (v @ v)
    r, t, u, _ = reads(kind="null")
    z = m.model.layers[27].post_attention_layernorm(real["mid"]).float()
    pos = z @ r
    margin = pos + 2 * (z @ (t - u)) - 0.7 * (z @ u)
    dest = json.loads((OUT / "echo-plateau-phrases.json").read_text())[panel]
    assert dest["rows"] == rows
    stop = torch.tensor(dest["measure"][key])[:, 1] == END
    y = torch.tensor([a["expected"] for a in rows])
    late = torch.tensor([a["call"] for a in rows])
    keep = {
        "necessary": y,
        "unnecessary": ~y & late,
        "already_off": ~y & ~late,
        "intercept_needed": y & late & stop,
        "intercept_excess": ~y & late & stop,
        "needed_and_taken": y & late,
    }
    report = {}
    for group, mask in keep.items():
        if int(mask.sum()) == 0:
            continue
        a, b, c = send[mask], pos[mask], margin[mask]
        report[group] = dict(
            n=len(a),
            upstream_pos=int((a > 0).sum()),
            upstream_neg=int((a < 0).sum()),
            downstream_pos=int((b > 0).sum()),
            mean_up=float(a.mean()),
            mean_down=float(b.mean()),
            average_margin=float(c.mean()),
            ends=int(stop[mask].sum()),
        )
    corr = float(torch.corrcoef(torch.stack([send, pos]))[0, 1])
    print(
        panel,
        len(send),
        round(corr, 3),
        [
            (k, u["n"], u["upstream_pos"], u["downstream_pos"], u["ends"])
            for k, u in report.items()
        ],
    )
    return dict(
        program=key,
        groups=report,
        pearson=corr,
        uid=[u["uid"] for u in rows],
        upstream=send.tolist(),
        downstream=pos.tolist(),
        margin=margin.tolist(),
        end=stop.tolist(),
    )


if __name__ == "__main__":
    model = model_at()
    out = {p: audit(model, p) for p in ("role", "cube", "shift", "extra")}
    save(OUT / "echo-origin.json", out)
