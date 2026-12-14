"""Where can the product of the two measured signals actually change a choice?

Diagnostic residual additions on a single position, plus a search for two
quiet original cells on construction data. No averaging over BFCL events.
"""

import time, json
from .common import torch, model_at, OUT, save
from .logic import ALL, TEST
from .directions import stored, TIMING, mean_difference, natural_write
from .native import samples
from .screen import summary
from .product import two_axes
from .replay import Replay


def actual_quiet(m, i):
    groups = samples(i, "ln2")
    targets = ALL + TIMING + ("scope-source-0", "order-source-0")
    groups.update({g: stored(g)[i]["ln2"] for g in targets})
    peak = []
    rms = []
    b = m.model.layers[i].mlp
    norms = b.down_proj.weight.float().norm(dim=0)
    for z in groups.values():
        parts = []
        for x in z.bfloat16().split(384):
            parts.append(b.act_fn(b.gate_proj(x)) * b.up_proj(x))
        a = torch.cat(parts).float()
        peak.append(a.abs().amax(0) * norms)
        rms.append(a.square().mean(0).sqrt() * norms)
    worst = torch.stack(rms).amax(0)
    greatest = torch.stack(peak).amax(0)
    selected = worst.argsort()[:8].tolist()
    return dict(
        quiet=selected,
        rms=worst[selected].tolist(),
        peak=greatest[selected].tolist(),
        median=[float(worst.median()), float(greatest.median())],
    )


def output_axes(m, i):
    tag = ALL[0]
    h = stored(tag)
    raw = mean_difference(h[i]["post"])
    choices = {"res": raw}
    for j, a in ((17, 1), (18, 11), (21, 12), (21, 13), (24, 6), (24, 7)):
        choices[f"h{j}_{a}"] = natural_write(m, j, a, "head", (tag,))
        if j > i and a in (11, 12, 6):
            x = m.model.layers[j]
            q = natural_write(m, j, a, "ln1", (tag,))
            W = x.self_attn.q_proj.weight.float()[a * 128 : (a + 1) * 128]
            choices[f"q{j}_{a}"] = (q @ W) * x.input_layernorm.weight.float()
    for j in (19, 27):
        choices[f"mlp{j}"] = mean_difference(h[j]["mlp"])
    choices["unembed"] = m.lm_head.weight[151657].float() * m.model.norm.weight.float()
    seed = torch.Generator().manual_seed(35000 + i)
    choices["shuffled"] = raw[torch.randperm(2048, generator=seed)]
    return {k: v * (raw.norm() / v.norm()) for k, v in choices.items()}


def interventions(m, p, i, rank=512, style="paired"):
    s = stored(p.tag)[i]
    e, b = two_axes(i, rank, style)
    a = s["ln2"].float()
    c = (a @ e) * (a @ b)
    w = output_axes(m, i)
    if i == 27:
        for j in (4, 8, 16):
            entries = json.loads((OUT / "mlp-if-source-0.json").read_text())["rank"]
            ids = [u["channel"] for u in entries[:j]]
            D = m.model.layers[i].mlp.down_proj.weight[:, ids].float()
            v = D @ mean_difference(stored(ALL[0])[i]["z"][:, ids])
            w[f"top{j}"] = v * (w["res"].norm() / v.norm())
    score = {"base": summary(p.original, p.original)}
    arms = [(f"{k}x{f}", v * f) for k, v in w.items() for f in (1, 2, 4)]
    for start in range(0, len(arms), 12):
        group = arms[start : start + 12]
        offset = c[None, :, None] * torch.stack([v for k, v in group])[:, None, :]
        y = (s["post"].float()[None] + offset).bfloat16()
        z = p.run(start=i + 1, x=torch.cat([s["post"][None], y]))
        assert torch.equal(z[0], p.reference)
        for (name, _), u in zip(group, p.stats(z[1:])):
            score[name] = summary(u, p.original)
        del z
    return score


@torch.inference_mode()
def main():
    m = model_at()
    order = (17, 19, 15, 21, 27, 16, 24)
    quiet = {}
    for i in order:
        quiet[i] = actual_quiet(m, i)
        print(i, "quiet", quiet[i]["quiet"][:2], quiet[i]["rms"][:2], flush=True)
        save(OUT / "quiet.json", quiet)
    data = {}
    start = time.perf_counter()
    for j, tag in enumerate([TEST[k] for k in (4, 5, 3, 1, 6, 7, 0, 2)]):
        p = Replay(m, tag)
        for i in order:
            z = interventions(m, p, i)
            data.setdefault(i, {})[tag] = z
            print(
                tag,
                i,
                z["base"]["ok"],
                round(time.perf_counter() - start, 1),
                sorted([(v["ok"], k, v["loss"]) for k, v in z.items()], reverse=True)[
                    :2
                ],
                flush=True,
            )
            save(OUT / "product-paths.json", data)


if __name__ == "__main__":
    main()
