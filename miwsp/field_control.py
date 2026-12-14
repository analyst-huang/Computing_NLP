"""Conditional field closure at a real string-value boundary.

Independently investigate an error visible within the xLAM development
panel. Only new artificial support examples determine the arithmetic.
"""

from functools import lru_cache
from collections import defaultdict
from argparse import ArgumentParser
import torch.nn.functional as F
from .common import OUT, WORK, torch, model_at, save, cache
from .fields import END_QUOTED, CONTINUE_QUOTED
from .replay import Replay, run_check, alt_rows
from .screen import summary, screen
from .directions import (
    inputs,
    stored,
    backgrounds,
    project,
    mean_difference,
    COND,
    TIMING,
)
from .native import samples
from .round8 import set_cell
from .product import protect
from .first_edit import available
from .scan import contrast

SOURCE = ("field-source-0", "field-source-1")
TEST = ("field-dev-0", "field-dev-1")


def active(m):
    b = m.model.layers[27]
    gain = m.model.norm.weight.float()
    direction = (
        m.lm_head.weight[END_QUOTED].float() - m.lm_head.weight[CONTINUE_QUOTED].float()
    ) * gain
    source = torch.cat(inputs(27, "post", SOURCE))
    rms = (source.square().mean(1) + m.model.norm.variance_epsilon).sqrt()
    v = direction / rms.median()
    read = v @ b.mlp.down_proj.weight.float()
    z = torch.cat(inputs(27, "z", SOURCE))
    change = 2 * mean_difference(z)
    order = (read * change).argsort(descending=True)
    return v, read, change, order


def locate(m, p):
    b = m.model.layers[27]
    v, r, c, rank = active(m)
    z = stored(p.tag)[27]
    assert torch.equal(b.mlp.down_proj(z["z"]), z["mlp"])
    sets = {
        "self": [],
        **{f"top{n}": rank[:n].tolist() for n in (1, 4, 16, 64, 256)},
        "opposite": rank[-16:].tolist(),
        "others": rank[16:].tolist(),
        "all": rank.tolist(),
    }
    rows = defaultdict(dict)
    for part in ("gate", "up", "z"):
        h = z[part][None].repeat(len(sets), 1, 1)
        for j, ids in enumerate(sets.values()):
            h[j, :, ids] = alt_rows(z[part][:, ids])
        if part == "gate":
            h = F.silu(h) * z["up"]
        if part == "up":
            h = F.silu(z["gate"]) * h
        x = b.mlp.down_proj(h) + z["mid"]
        y = p.readout(x)
        assert torch.equal(y[0], p.reference)
        for k, data in zip(sets, p.stats(y)):
            rows[part][k] = contrast(p, data, p.original, "swap")
    return dict(
        reference=summary(p.original, p.original),
        candidates=[
            dict(
                cell=int(j),
                read=float(r[j]),
                diff=float(c[j]),
                effect=float(r[j] * c[j]),
            )
            for j in rank[:32]
        ],
        swaps=rows,
    )


@lru_cache(maxsize=4)
def groups():
    b = backgrounds()
    roles = defaultdict(list)
    x = b[27, "ln2"].float()
    for j, (_, group, k, _) in enumerate(b["info"]):
        roles[k].append(x[j])
    return {key: torch.stack(value) for key, value in roles.items()}


@lru_cache(maxsize=4)
def turn():
    pos = [x[j::2].mean(0) for x in inputs(27, "ln2", SOURCE) for j in (0, 1)]
    off = [g.mean(0) for k, g in groups().items() if k not in ("close", "comma")]
    off += [
        v.mean(0)
        for k, v in samples(27, "ln2").items()
        if k in ("plain_reply", "plain_prompt", "tool_prompt")
    ]
    off += [v.mean(0) for v in inputs(27, "ln2", TIMING + COND)]
    t = torch.stack(pos).mean(0)
    u = torch.stack(off).mean(0)
    return (
        project(t, [x - t for x in pos[:-1]] + off),
        project(u, [x - u for x in off[:-1]] + pos),
        off,
    )


@lru_cache(maxsize=16)
def direction(kind, rank):
    t, b, off = turn()
    h = inputs(27, "ln2", SOURCE)
    end = [x[::2].mean(0) for x in h]
    commas = [x[1::2].mean(0) for x in h]
    if kind in ("transfer", "extra"):
        commas.append(groups()["comma"].mean(0))
    if kind == "extra":
        end.append(groups()["close"].mean(0))
    z = torch.stack(end).mean(0)
    r = protect(z, commas + [x - z for x in end[:-1]] + off, 27, rank)
    return r, t, b


def plans(m):
    v, r, c, rank = active(m)
    b = m.model.layers[27].mlp
    cell_index = available(27)
    assert cell_index != 4537
    table = {}
    for n in (1, 4, 16):
        from .weights import Piece

        name = f"argxn{n}"
        take = rank[:n]
        col = torch.zeros_like(r)
        col[take] = 1
        table[name] = [Piece(name, 27, "down", v / (v @ v), col * r, scale=0.5)]
    for kind in ("paired", "transfer", "extra"):
        for d in (128, 512, 1024):
            k, t, bg = direction(kind, d)
            for h in (0.25, 0.5):
                for mode in ("direct", "native"):
                    if mode == "direct":
                        w = v / (v @ v)
                    else:
                        ids = rank[:16]
                        w = b.down_proj.weight[:, ids].float() @ c[ids]
                        w = w / (w @ v)
                    gate = (k - h * t - bg) * (6 / (1 - h))
                    for power in (4, 8):
                        label = f"argx{kind[0]}r{d}t{int(100*h)}{mode[0]}x{power}"
                        a = w * power / float(F.silu(torch.tensor(6.0)))
                        scale = 2 ** round(float(torch.log2(a.norm() / t.norm())) * 0.5)
                        table[label] = set_cell(
                            m, 27, cell_index, gate, t * scale, a / scale, label
                        )
    return table


def safety():
    data = defaultdict(dict)
    targets = {**{k: v for k, v in samples(27, "ln2").items()}}
    b = backgrounds("dev")
    x = b[27, "ln2"].float()
    roles = defaultdict(list)
    for j, (_, group, role, _) in enumerate(b["info"]):
        roles[role].append(j)
        if role in ("comma", "close"):
            roles[role + "_" + group].append(j)
    for s, ids in roles.items():
        targets["dev_" + s] = x[ids]
    for f in ("xdev", "extra", "shift-dev"):
        file = WORK / ("drift-" + f + ".pt")
        if file.exists():
            targets[f] = torch.load(file, mmap=True, weights_only=True)[
                "27_ln2"
            ].float()
    for kind in ("paired", "transfer", "extra"):
        for d in (128, 512, 1024):
            k, t, bg = direction(kind, d)
            for h in (0.25, 0.5):
                gate = (k - h * t - bg) * (6 / (1 - h))
                prefix = f"argx{kind[0]}r{d}t{int(100*h)}"
                for key, X in targets.items():
                    z = (
                        F.silu(X.float() @ gate)
                        * (X.float() @ t)
                        / F.silu(torch.tensor(6.0))
                    )
                    data[prefix][key] = dict(
                        n=len(X),
                        on=int((z > 0.25).sum()),
                        rms=float(z.square().mean().sqrt()),
                        mean=float(z.mean()),
                        peak=float(z.abs().max()),
                    )
    return data


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--cache", action="store_true")
    opt = ap.parse_args()
    m = model_at()
    if opt.cache:
        for tag in SOURCE + TEST:
            cache(tag, m)
            if not (WORK / "states" / (tag + ".pt")).exists():
                run_check(m, tag)
    r = {}
    for tag in TEST:
        p = Replay(m, tag)
        r[tag] = locate(m, p)
        print(
            tag,
            r[tag]["reference"]["ok"],
            {k: round(s["top16"]["fixed"][0], 2) for k, s in r[tag]["swaps"].items()},
            flush=True,
        )
        save(OUT / "field-path.json", r)
    save(OUT / "argx-background.json", safety())
    screen(m, plans(m), TEST, "argx-screen")


if __name__ == "__main__":
    main()
