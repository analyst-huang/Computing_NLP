"""Hold the prompt fixed, change only transmission from the polarity word.

The same K and V are shared by sibling heads. Route a modified cache to
exactly one reader. A one-dimensional V edit uses the polarity mean from
the other three construction cues, without this surface form or service.
Report the separately observed mass, decodability and actual effect.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import model_at, torch, OUT, save
from .cue_cache import sites, POSITIONS, direction
from .cube_read import tags, labels
from .directions import stored
from .values import prefill, from_heads, att
from .replay import Replay, alt_rows
from .scan import contrast
from .logic import auc
from .screen import summary


def trials(p, s, i, vh, u, poskey="cue"):
    q, k, v, mask = prefill(p, s, i)
    pos = sites(p)[:, POSITIONS.index(poskey)]
    ix = torch.arange(p.n)
    x = v[ix, vh, pos].float()
    power = x @ u
    sign = labels(p.n)["P"]
    a = power[sign > 0]
    b = power[sign < 0]
    span = (alt_rows(x) - x) @ u
    pieces = span[:, None] * u
    rotated = u.roll(31)
    rotated -= u * (rotated @ u)
    rotated /= rotated.norm()
    d = span[:, None] * rotated
    values = {
        "k": x,
        "v": alt_rows(x),
        "axis": x + pieces,
        "rest": alt_rows(x) - pieces,
        "rotate": x + d,
        "kv": alt_rows(x),
    }
    output = {}
    old = s[i]["head"]
    for name, y in values.items():
        was = v[ix, vh, pos].clone()
        prior = k[ix, vh, pos].clone()
        v[ix, vh, pos] = y.to(v)
        if "k" in name:
            k[ix, vh, pos] = alt_rows(prior)
        heads = att(q, k, v, mask)
        v[ix, vh, pos] = was
        k[ix, vh, pos] = prior
        for h in [vh * 2, vh * 2 + 1]:
            test = old.clone()
            test[:, h] = heads[:, h]
            output[f"h{h}_{name}"] = test
    assert torch.equal(att(q, k, v, mask), old)
    mass = []
    head_metrics = {}
    for h in [vh * 2, vh * 2 + 1]:
        z = (q[:, h].float() @ k[:, vh].float().transpose(-1, -2)) * 128 ** (-0.5)
        alpha = z.masked_fill(~mask[:, 0], -torch.inf).softmax(-1)[:, 0]
        w = alpha[ix, pos]
        mass.append(float(w.mean()))
        # The isolated contribution along u and its visibility in the
        # entire head. The latter includes values of all other positions.
        signal = old[:, h].float() @ u
        local = w * power
        head_metrics[h] = dict(
            mass=float(w.mean()),
            min=float(w.min()),
            max=float(w.max()),
            local_auc=auc(local[sign > 0], local[sign < 0]),
            head_auc=auc(signal[sign > 0], signal[sign < 0]),
            effective=float((w * span.abs()).mean()),
        )
        donor = old.clone()
        donor[:, h] = alt_rows(old[:, h])
        output[f"h{h}_whole"] = donor
    return (
        dict(
            auc=auc(a, b),
            gap=float(a.mean() - b.mean()),
            pair=float(((power - alt_rows(power)) * sign > 0).float().mean()),
            presence=head_metrics,
        ),
        output,
    )


def evaluate(p, j, h, u, position):
    s = stored(p.tag)
    metadata, paths = trials(p, s, j, h, u, position)
    y = from_heads(p, s, j, torch.stack([s[j]["head"], *paths.values()]))
    assert torch.equal(y[0], p.original)
    records = {}
    E = labels(p.n)["E"]
    D = labels(p.n)["D"]
    for name, data in zip(paths, y[1:]):
        r = contrast(p, data, p.original, "swap")
        r.update(summary(data, p.original))
        c = (p.original[:, 0] - data[:, 0]) * D
        r["same"] = float(c[E > 0].mean())
        r["different"] = float(c[E < 0].mean())
        records[name] = r
    metadata["scores"] = records
    return metadata


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    m = model_at()
    contrast_source = direction(m)
    tasks = [(20, 3, "cue"), (17, 5, "cue"), (5, 3, "cue")]
    if a.all:
        tasks.extend([(16, 4, "cue"), (21, 7, "cue"), (15, 5, "json_end")])
    data = {}
    for idx, tag in enumerate(tags("dev")):
        p = Replay(m, tag)
        t = perf_counter()
        report = {}
        axis = (contrast_source.sum(0) - contrast_source[idx]) / 3
        for j, h, pos in tasks:
            v = axis[POSITIONS.index(pos), j, h]
            v = v / v.norm()
            r = evaluate(p, j, h, v, pos)
            report[f"{j}.{h}_{pos}"] = r
            print(
                tag,
                j,
                h,
                round(perf_counter() - t, 1),
                [
                    round(r["scores"][f"h{h*2}_{kind}"]["fixed"][0], 3)
                    for kind in ("v", "axis", "rest", "k", "kv", "whole")
                ],
                flush=True,
            )
        data[tag] = report
        save(OUT / "cue-path.json", data)


if __name__ == "__main__":
    main()
