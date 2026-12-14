"""Compile the directly mediated portion of a verbal contrast into W_Q.

Suppliers and targets are chosen before using any development query
changes. Use just the construction half of the intervention. Preserve
sign across positive and negative controls; no parameter is fit.
"""

import json
from functools import lru_cache
from .common import OUT, torch
from .aim_edit import cubes, load, read, regions, act, L, MASKS
from .aim_causal import decompose, masks
from .cube_read import tags
from .weights import Piece


def supplies(m):
    view = {}
    for k in ("opposite", "empty"):
        trace = json.loads((OUT / f"aim-senders-{k}.json").read_text())
        plans = masks(trace)
        for label in ("top4", "top16", "top64", "low16", "random16", "mlps", "heads"):
            view[k + label] = []
        for tag in tags("source"):
            s = load("aim-" + tag)["states"]
            a = s[k]
            b = s["match"]
            x = a[L]["pre"]
            delta = decompose(m, a, b)
            for label in (
                "top4",
                "top16",
                "top64",
                "low16",
                "random16",
                "mlps",
                "heads",
            ):
                y = (x.double() + delta[plans[label]].sum(0)).to(x)
                view[k + label].append((act(m, y) - act(m, x)).mean(0))
            del delta
    q = m.model.layers[L].self_attn.q_proj.weight.float()
    out = {}
    for label, values in view.items():
        u, v = [q @ torch.stack(values[j::2]).mean(0) for j in (0, 1)]
        out[label] = ((u + v) / 2, (u - v) / 2)
    return out


def design():
    for c, short in (("opposite", "opp"), ("empty", "no")):
        for part in ("top4", "top16", "top64", "low16", "random16", "mlps", "heads"):
            yield short + part, c + part, "four", 1.0, 1.0
        for k, n, r in [
            ("lite", "four", 0.5),
            ("positive", "positive", 1.0),
            ("unit", "one", 1.0),
            ("neigh", "neighbors", 1.0),
            ("raise", "four", 1.5),
            ("neg", "four", -1.0),
        ]:
            yield short + k, c + "top16", n, r, r


@lru_cache(maxsize=1)
@torch.inference_mode()
def plans(m):
    c = cubes(m, "source")
    rs = read(m, c, "pure", "soft512")
    ws = supplies(m)
    label = {}
    for name, source, mask, t, a in design():
        base = "supply" + name
        ops = []
        for j, (start, end, coef) in enumerate(zip(rs, ws[source], (t, a))):
            for r in regions(MASKS[mask]):
                ops.append(
                    Piece(
                        "aim" + base + "_" + str(j) + "_" + str(r.start),
                        L,
                        "q",
                        end[r].clone(),
                        start.clone(),
                        coef,
                        row=r.start,
                    )
                )
        label[base] = ops
    return label


@lru_cache(maxsize=1)
@torch.inference_mode()
def scope_variants(m):
    """Change only the read covectors on two fixed path-derived writes."""
    c = cubes(m, "source")
    initial = plans(m)
    out = {}
    for name, scope, metric in [
        ("cued", "cued", "soft512"),
        ("both", "both", "soft512"),
        ("mixed", "all", "soft512"),
        ("isolated", "isolated", "soft512"),
        ("guards", "dense", "soft512"),
        ("soft", "pure", "soft128"),
        ("hard", "pure", "cut512"),
        ("raw", "pure", "raw"),
    ]:
        r, p = read(m, c, scope, metric)
        for number in (16, 64):
            label = "cover" + str(number) + name
            a = initial["supplyopptop" + str(number)]
            assert len(a) == 4
            out[label] = [
                op.changed(
                    read=r if j < 2 else p,
                    label="aim" + label + "_" + str(j // 2) + "_" + str(op.row),
                )
                for j, op in enumerate(a)
            ]
    return out
