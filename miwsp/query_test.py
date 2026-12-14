"""Which query rows implement an edit, and through which downstream heads?

The local tests here never change stored evaluation runs or decoding. Local
restoration, cross-domain transfer and physical parameter controls address
different questions. Source data enter only through analytic edit factors.
"""

from argparse import ArgumentParser
import time
from .common import model_at, OUT, torch, save
from .directions import COND, stored, natural_write
from .round3 import q_head
from .weights import Piece, variant
from .screen import score, summary
from .replay import Replay

TAGS = [k.replace("source", "dev") for k in COND]
I = 18
H = 11


def geometric(model, op, num=16):
    layer = model.model.layers[I].self_attn
    raw = layer.q_proj.weight[H * 128 : (H + 1) * 128].float()
    left = op.write / op.write.norm()
    right = op.read / op.read.norm()
    arms = {
        "edit": [op],
        "reverse": [op.changed(scale=-op.scale)],
        "neighbor_same": [op.changed(row=(H - 1) * 128)],
        "erase_left": [
            Piece("remove_q_axis", I, "q", left, left @ raw, -1.0, row=H * 128)
        ],
        "erase_right": [
            Piece("remove_input_axis", I, "q", raw @ right, right, -1.0, row=H * 128)
        ],
    }
    u = natural_write(model, I, H - 1, "ln1", (COND[0],))
    arms["neighbor_native"] = [
        op.changed(row=(H - 1) * 128, write=u * (op.write.norm() / u.norm()))
    ]
    seed = torch.Generator().manual_seed(561427)
    for j in range(num):
        shuffled = op.write[torch.randperm(128, generator=seed)]
        arms[f"permutation{j}"] = [op.changed(write=shuffled)]
    return arms


def factored(p, s, q, op):
    pre = s[I]["pre"][None]
    a = s[I]["q"][:, H]
    b = q[:, H]
    # Detached projected query is after norm and position encoding.
    n = len(b)
    assert n == 48
    ix = torch.arange(n)
    # A +4 cyclic shift preserves the predicate, result index and polarity
    # role while changing the service. Swapping bit zero reverses outcome.
    same = (ix + 4) % n
    opposite = same ^ 1
    arms = [
        "self",
        "edit",
        "drop_read",
        "transfer_read",
        "reverse_read",
        "within_switch",
        "zeroQ",
        "zeroQ_neighbor",
        "muteHead",
        "muteHead_neighbor",
        "original_same",
        "original_other",
        "restore_q",
        "clamp19",
        "clamp21.12",
        "clamp24.6",
        "clamp27",
        "clampLate",
        "restore21.12",
    ]
    # Only transfer the scalar coefficient, keeping the original recipient query
    # before normalization and rotation. Include the true BF16 intervention.
    att = p.layers[I].self_attn
    raw = s[I]["ln1"].float() @ att.q_proj.weight[H * 128 : (H + 1) * 128].float().T
    r = s[I]["ln1"].float() @ op.read
    from transformers.models.qwen3.modeling_qwen3 import rotate_half

    cos, sin = (v[:, 0] for v in p.rope)

    def transport(mapping):
        z = raw + op.scale * r[mapping, None] * op.write[None]
        h = att.q_norm(z.bfloat16())
        return h * cos + rotate_half(h) * sin

    transfer = {
        "drop_read": transport(ix) * 0 + a,
        "transfer_read": transport(same),
        "reverse_read": transport(opposite),
        "within_switch": transport(ix ^ 1),
    }

    def change(i, site, x):
        if i == I and site == "q":
            y = x.clone()
            for j, key in enumerate(arms):
                if key == "self" or key.startswith("mute"):
                    continue
                if key == "zeroQ":
                    y[j, :, H] = 0
                elif key == "zeroQ_neighbor":
                    y[j, :, H - 1] = 0
                elif key.startswith("original"):
                    y[j, :, H] = a[same if key == "original_same" else opposite]
                elif key in transfer:
                    y[j, :, H] = transfer[key]
                else:
                    y[j, :, H] = b
            return y
        if i == I and site == "head":
            y = x.clone()
            y[arms.index("muteHead"), :, H] = 0
            y[arms.index("muteHead_neighbor"), :, H - 1] = 0
            return y
        if i > I and site in ("mlp", "head"):
            y = x.clone()
            for j, key in enumerate(arms):
                if key == "clamp19" and i == 19 and site == "mlp":
                    y[j] = s[i][site]
                if key == "clamp27" and i == 27 and site == "mlp":
                    y[j] = s[i][site]
                if key in ("clamp21.12", "clamp24.6") and site == "head":
                    l, h = map(int, key[5:].split("."))
                    if i == l:
                        y[j, :, h] = s[i][site][:, h]
                if key in ("clampLate", "restore21.12") and i >= 19:
                    y[j] = s[i][site]
                    if key == "restore21.12" and i == 21 and site == "head":
                        y[j, :, 12] = x[arms.index("edit"), :, 12]
            return y
        return x

    z = p.run(change, start=I, x=pre.expand(len(arms), -1, -1))
    assert torch.equal(z[0], p.reference)
    assert torch.equal(z[arms.index("restore_q")], z[1])
    assert torch.equal(z[arms.index("drop_read")], z[0])
    return z, arms, r


@torch.inference_mode()
def test(model, op, tag):
    p = Replay(model, tag)
    s = stored(tag)
    # Same prefix in all arms. Recompute this and all later blocks each time.
    seen = {}

    def capture(i, k, x):
        if i == I and k == "q":
            seen["query"] = x[0].clone()
        return x

    def restore(i, k, x):
        if i == I and k == "q":
            x = x.clone()
            x[:, :, H] = s[i]["q"][None, :, H]
        return x

    with variant(model, [op]):
        full = p.run(capture, start=I, x=s[I]["pre"][None])[0]
        fixed = p.run(restore, start=I, x=s[I]["pre"][None])[0]
    assert torch.equal(fixed, p.reference)
    q = seen["query"]
    keep = [i for i in range(16) if i != H]
    assert torch.equal(q[:, keep], s[I]["q"][:, keep])
    z, arms, r = factored(p, s, q, op)
    assert torch.equal(z[1], full)
    values = p.stats(z)
    del z
    report = {k: summary(v, p.original) for k, v in zip(arms, values)}
    params = geometric(model, op)
    outcomes = score(model, tag, {I: list(params.items())})
    assert torch.equal(outcomes["edit"], values[1])
    changes = {k: summary(v, p.original) for k, v in outcomes.items()}
    draws = [v["ok"] for k, v in changes.items() if k.startswith("permutation")]
    return dict(
        activation=report,
        weights=changes,
        tag=tag,
        restore_logits_bitwise=True,
        other_queries_bitwise=True,
        read=r.tolist(),
        permutation_range=[min(draws), max(draws)],
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--rank", default=-1, type=int)
    ap.add_argument("--gain", default=8, type=int)
    a = ap.parse_args()
    m = model_at()
    op = q_head(m, a.rank).changed(scale=a.gain)
    t = time.perf_counter()
    data = {}
    for tag in TAGS:
        data[tag] = test(m, op, tag)
        print(
            tag,
            round(time.perf_counter() - t, 1),
            [(k, z["ok"]) for k, z in data[tag]["activation"].items()][:13],
            data[tag]["permutation_range"],
            flush=True,
        )
        save(OUT / f"q-test-{a.rank}-{a.gain}.json", data)
