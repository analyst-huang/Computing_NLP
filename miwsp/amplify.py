"""Trace a late residual contrast into Qwen3's SwiGLU reads and writes."""

from .common import OUT, save, torch, model_at
from .replay import Replay, alt_rows
from .scan import states, contrast
from .edges import senders

L = 27


def effects(p, s):
    """Signed mean contribution with fixed competitor and paired RMS divisor."""
    b = p.layers[L]
    f = p.model.model.norm
    y = s["post"].float()
    rms = (y.square().mean(-1) + f.variance_epsilon).sqrt()
    inv = 0.5 * (rms[::2].reciprocal() + rms[1::2].reciprocal())
    v = p.model.lm_head.weight
    w = (
        (v[p.y].float() - v[p.foil[::2]].float())
        * f.weight.float()[None]
        * inv[:, None]
    )
    read = w @ b.mlp.down_proj.weight.float()
    gate = b.mlp.act_fn(s["gate"]).float()
    up = s["up"].float()
    dz = s["z"][::2].float() - s["z"][1::2].float()
    dg = (gate[::2] - gate[1::2]) * (up[::2] + up[1::2]) * 0.5
    du = (up[::2] - up[1::2]) * (gate[::2] + gate[1::2]) * 0.5
    return tuple((x * read).mean(0) for x in (dz, dg, du))


def last(p, s, choices):
    """Replace only z, keep the original incoming residual for each prompt."""
    results = {}
    names = list(choices)
    for j in range(0, len(names), 12):
        batch = names[j : j + 12]
        z = torch.stack([choices[n] for n in batch])
        end = s["mid"][None] + p.layers[L].mlp.down_proj(z)
        scores = p.stats(p.readout(end))
        for key, trial in zip(batch, scores):
            if key == "self":
                assert torch.equal(trial, p.original)
            r = contrast(p, trial, p.original, "swap")
            r["ok"] = int((trial[:, 2] == p.target.float()).sum())
            r["mean"] = [float(trial[k::2, 0].mean()) for k in (0, 1)]
            results[key] = r
    return results


def change(t, replace, ix):
    if ix is None:
        return replace
    out = t.clone()
    out[:, ix] = replace[:, ix]
    return out


def paths(p, s, probes, top):
    b = p.layers[L]
    gate = s["gate"]
    up = s["up"]
    z = s["z"]
    tests = {}
    for name, delta in probes.items():
        # Keep every omitted edge fixed. Only the named incoming write differs.
        adapted = (s["mid"].float() + delta).to(gate)
        h = b.post_attention_layernorm(adapted)
        g = b.mlp.gate_proj(h)
        u = b.mlp.up_proj(h)
        for part, t in (
            ("gate", b.mlp.act_fn(g) * up),
            ("up", b.mlp.act_fn(gate) * u),
            ("both", b.mlp.act_fn(g) * u),
        ):
            for label, ix in (("all", None), ("top16", top[:16]), ("top1", top[:1])):
                tests[name + "_" + part + "_" + label] = change(z, t, ix)
    return last(p, s, tests)


@torch.inference_mode()
def trace(model, tag, order=None):
    p = Replay(model, tag)
    ref = states(tag)
    s = ref[L]
    v, g, u = effects(p, s)
    if order is None:
        # Rank only once, from source families.
        order = v.argsort(descending=True)
    b = p.layers[L]
    table = []
    for j in torch.cat([order[:64], order[-16:]]):
        table.append(
            dict(
                channel=int(j),
                contribution=float(v[j]),
                gate=float(g[j]),
                up=float(u[j]),
                rounding=float(v[j] - g[j] - u[j]),
                norm_gate=float(b.mlp.gate_proj.weight[j].float().norm()),
                norm_up=float(b.mlp.up_proj.weight[j].float().norm()),
                norm_down=float(b.mlp.down_proj.weight[:, j].float().norm()),
            )
        )
    z = s["z"]
    donor = alt_rows(z)
    zero = torch.zeros_like(z)
    trials = dict(self=z, all_swapped=donor, zero=zero)
    for k in (1, 4, 16, 64, 256):
        for name, ix in (("top", order[:k]), ("opposing", order[-k:])):
            trials[f"{name}{k}_swap"] = change(z, donor, ix)
            trials[f"{name}{k}_silence"] = change(z, zero, ix)
            trials[f"{name}{k}_restore"] = change(zero, z, ix)
            trials[f"{name}{k}_restore_in_swap"] = change(donor, z, ix)
    rng = torch.Generator().manual_seed(772396)
    for j in range(24):
        rand = torch.randperm(6144, generator=rng)[:16]
        trials[f"random{j}_swap"] = change(z, donor, rand)
    outcomes = last(p, s, trials)
    diff = senders(p, ref, L)
    probes = {"whole_input": alt_rows(s["mid"]).float() - s["mid"].float()}
    for i, h in [
        (17, 1),
        (19, "M"),
        (21, 12),
        (21, 13),
        (23, 6),
        (24, 6),
        (24, 7),
        (21, 5),
        (24, 2),
    ]:
        probes[f"{i}.{h}"] = diff[i, h]
    end = paths(p, s, probes, order)
    report = dict(
        tag=tag,
        n=p.n,
        signed_mlp=float(v.sum()),
        gate=float(g.sum()),
        up=float(u.sum()),
        rank=table,
        outcomes=outcomes,
        direct=end,
    )
    save(OUT / f"mlp-{tag}.json", report)
    print(
        tag,
        "signed",
        round(float(v.sum()), 2),
        "lead",
        [(r["channel"], round(r["contribution"], 2)) for r in table[:4]],
        "actual",
        [
            round(outcomes[k]["fixed"][0], 2)
            for k in ("all_swapped", "top1_swap", "top16_swap", "top64_swap")
        ],
        "gate vs up",
        [
            round(end["whole_input_" + op + "_all"]["fixed"][0], 2)
            for op in ("gate", "up")
        ],
        flush=True,
    )
    return order


if __name__ == "__main__":
    m = model_at()
    for tags in [
        ("if-source-0", "if-dev-0", "unless-dev-0", "if-dev-1", "unless-dev-1"),
        ("scope-source-0", "scope-dev-0", "wait-dev-0", "wait-dev-1"),
    ]:
        order = None
        for tag in tags:
            order = trace(m, tag, order)
