"""Locate the readers of a stored value at a specific earlier position."""

import time
from argparse import ArgumentParser
from .common import model_at, torch, OUT, save
from .replay import Replay, alt_rows
from .routing import att, from_heads, repeat_kv
from .scan import states, contrast


def prefill(p, s, i):
    kp, vp = p.kv[i]
    q = s[i]["q"][:, :, None].contiguous()
    k = torch.cat([kp, s[i]["k"][:, :, None]], 2)
    v = torch.cat([vp, s[i]["v"][:, :, None]], 2)
    mask = p.inputs["attention_mask"][:, None, None, :].bool()
    assert torch.equal(att(q, k, v, mask), s[i]["head"])
    return q, k, v, mask


def context(q, k, v, mask, idx):
    z = (q.float() @ repeat_kv(k, 2).float().transpose(-1, -2)) * 128 ** (-0.5)
    weights = z.masked_fill(~mask, -torch.inf).softmax(-1)[:, :, 0]
    mass = weights[:, :, idx].sum(2)
    alt = v.clone()
    alt[:, :, idx] = alt_rows(v[:, :, idx])
    y = att(q, k, alt, mask)
    return y, mass


def score(p, s, i, idx, subset=None):
    q, k, v, mask = prefill(p, s, i)
    base = s[i]["head"]
    heads, mass = context(q, k, v, mask, idx)
    if subset is None:
        subset = range(16)
    choices = {"self": [], "all": list(range(16))}
    for h in subset:
        choices[f"h{h}"] = [h]
        choices[f"kv{h//2}"] = [h // 2 * 2, h // 2 * 2 + 1]
    x = base[None].repeat(len(choices), 1, 1, 1)
    for j, ids in enumerate(choices.values()):
        if ids:
            x[j, :, ids] = heads[:, ids]
    y = from_heads(p, s, i, x)
    assert torch.equal(y[0], p.original)
    entries = {}
    for name, r in zip(choices, y):
        ids = choices[name]
        entries[name] = dict(
            mass=[mass[z::2, ids].mean(0).tolist() for z in (0, 1)],
            outcome=contrast(p, r, p.original, "swap"),
        )
    return entries


@torch.inference_mode()
def run(m, tag):
    f = tag.startswith("fit")
    positions = (
        {"post_role": [-5], "pre_role": [-8]}
        if f
        else {"post_role": [-5], "json_end": [-11]}
    )
    p = Replay(m, tag)
    s = states(tag)
    t = time.perf_counter()
    info = dict(tag=tag, sites=positions, results={})
    for i in ((15, 17, 16, 18) if f else (19, 18, 17, 16)):
        for key, idx in positions.items():
            out = score(p, s, i, idx)
            info["results"][f"{i}.{key}"] = out
            best = sorted(
                [
                    (round(v["outcome"]["fixed"][0], 2), k)
                    for k, v in out.items()
                    if k.startswith("h")
                ],
                key=lambda x: abs(x[0]),
                reverse=True,
            )
            print(
                tag,
                round(time.perf_counter() - t, 1),
                i,
                key,
                round(out["all"]["outcome"]["fixed"][0], 2),
                best[:3],
                flush=True,
            )
            save(OUT / f"values-{tag}.json", info)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tags", nargs="+")
    args = ap.parse_args()
    m = model_at()
    for tag in args.tags:
        run(m, tag)
