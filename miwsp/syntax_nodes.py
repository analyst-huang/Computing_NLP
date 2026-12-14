"""Trace the field-independent raw-JSON effect of rotating a layer 19 write.

Select late MLP cells from source services only. Keep the best old
non-brace, non-tag token fixed within a prompt. Test on unseen service
families. Compare swapping those z values, the gate read, and the up read.
"""

from time import perf_counter
from functools import lru_cache
from .common import OUT, WORK, save, model_at, torch
from .write_path import BRACE, CALL, measure
from .replay import Replay
from .directions import stored
from .initial import ELIG, ELIG_DEV, MORE, OTHER
from .weights import variant, read

LAYERS = (20, 24, 27)


def observe(p, s, ops):
    cache = {}

    def capture(i, k, x):
        if k == "post" or (k in ("gate", "up", "z", "mlp", "mid") and i in LAYERS):
            cache[i, k] = x[0].clone()
        return x

    with variant(p.model, ops):
        y = p.run(capture, start=19, x=s[19]["pre"][None])[0]
    return cache, y


@lru_cache(maxsize=4)
def ops():
    return [read(WORK / "plans" / z) for z in ("stage-adapt", "stage-less")]


def pair(p):
    s = stored(p.tag)
    u, v = [observe(p, s, x) for x in ops()]
    other = u[1].clone()
    other[:, (CALL, BRACE)] = -torch.inf
    return u, v, other.argmax(-1)


@torch.inference_mode()
def ranked(m):
    contrib = {i: [] for i in LAYERS}
    actual = {i: [] for i in LAYERS}
    for tag in ELIG + MORE:
        p = Replay(m, tag)
        (a, w), (b, y), idx = pair(p)
        g = m.model.norm
        # Old trajectories frozen as linearization points. Only the
        # unsupported member is used for this channel ranking.
        direction = (
            m.lm_head.weight[idx].float() - m.lm_head.weight[BRACE].float()
        ) * g.weight.float()
        rho = (a[27, "post"].float().square().mean(-1) + g.variance_epsilon).sqrt()
        row = direction / rho[:, None]
        for i in LAYERS:
            z = b[i, "z"].float() - a[i, "z"].float()
            d = m.model.layers[i].mlp.down_proj.weight.float()
            source = z * (row @ d)
            observed = ((b[i, "mlp"].float() - a[i, "mlp"].float()) * row).sum(-1)
            contrib[i].append(source[1::2])
            actual[i].append(observed[1::2])
    answer = {}
    for i, v in contrib.items():
        u = torch.cat(v).mean(0)
        order = u.argsort(descending=True)
        answer[i] = dict(
            actual=float(torch.cat(actual[i]).mean()),
            approx=float(u.sum()),
            positive=float(u.clamp_min(0).sum()),
            negative=float(u.clamp_max(0).sum()),
            first=order[:128].tolist(),
            last=order[-16:].tolist(),
            sum={n: float(u[order[:n]].sum()) for n in (1, 4, 16, 64, 128)},
        )
    return answer


def test(p, idx):
    (a, w), (b, y), ref = pair(p)
    rec = {key: measure(value, w, ref) for key, value in (("old", w), ("new", y))}
    rng = torch.Generator().manual_seed(57402)
    for i in LAYERS:
        indices = idx[i]
        top = indices["first"]
        random = torch.randperm(6144, generator=rng)[:16].tolist()
        categories = {
            **{f"n{n}": top[:n] for n in (1, 4, 16, 64, 128)},
            "reverse": indices["last"],
            "random": random,
            "next": top[16:32],
            "rest": [j for j in range(6144) if j not in top[:16]],
            "whole": list(range(6144)),
        }
        versions = [("id", "z", [])]
        for k, subset in categories.items():
            for field in (
                ("gate", "up", "z") if k in ("n16", "n64", "whole") else ("z",)
            ):
                versions.append((k + "_" + field, field, subset))
        for label, source, donor, check in (("new", b, a, y), ("old", a, b, w)):
            for start in range(0, len(versions), 10):
                choices = versions[start : start + 10]

                def replace(j, k, x):
                    if j != i or k not in ("gate", "up", "z"):
                        return x
                    z = x.clone()
                    for n, (_, field, rows) in enumerate(choices):
                        if k == field:
                            z[n, :, rows] = donor[i, k][:, rows]
                    return z

                vals = p.run(
                    replace,
                    start=i,
                    x=source[i - 1, "post"][None].expand(len(choices), -1, -1),
                )
                for (name, _, _), v in zip(choices, vals):
                    if name == "id":
                        assert torch.equal(v, check)
                    rec[f"{i}_{label}_{name}"] = measure(v, w, ref)
    return rec


@torch.inference_mode()
def main():
    t = perf_counter()
    m = model_at()
    d = ranked(m)
    print(
        "index", [(i, d[i]["first"][:4], d[i]["sum"][16]) for i in LAYERS], flush=True
    )
    obj = dict(rank=d, dev={})
    for tag in ELIG_DEV + OTHER:
        p = Replay(m, tag)
        v = test(p, d)
        obj["dev"][tag] = v
        save(OUT / "syntax-nodes.json", obj)
        print(
            tag,
            round(perf_counter() - t, 1),
            [
                v[k]["unsupported"]["raw"]
                for k in (
                    "old",
                    "new",
                    "24_old_n16_z",
                    "24_old_rest_z",
                    "24_new_n16_z",
                    "24_new_rest_z",
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    main()
