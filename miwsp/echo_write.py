"""How specific is the delayed EOS write to one row of the vocabulary?

Because input and output embeddings are tied, increasing a word's score
can release a correlated unrelated token at the same location. Compare
fixed directions via the geometry of the original output matrix only.
Keep the target vs mean-vocabulary displacement constant. Never use a
reference answer, observed failure token or gradient for this arithmetic.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import OUT, model_at, save, torch
from .echo_stop import CELL, END, L, plans as first
from .echo_real import cache
from .offtarget import layer_after, measure


@lru_cache(maxsize=1)
@torch.inference_mode()
def basis(m):
    v = m.lm_head.weight
    norm = m.model.norm.weight.double()
    mean = v.double().mean(0)
    cov = torch.zeros(len(mean), len(mean), dtype=torch.float64)
    for z in v.split(4096):
        x = (z.double() - mean) * norm
        cov.addmm_(x.T, x)
    cov /= len(v)
    raw = v[END].double() * norm
    d = raw - mean * norm
    scale = torch.trace(cov) / len(mean)
    out = {"raw": raw, "center": d, "natural": (v[END].double() - mean) / norm}
    eye = torch.eye(len(norm), dtype=torch.float64)
    for name, power in [
        ("full", 0.0),
        ("light", 0.125),
        ("middle", 1.0),
        ("heavy", 8.0),
    ]:
        out[name] = torch.linalg.solve(cov + scale * power * eye, d)

    def projected(y):
        assert torch.all(y.isfinite())
        assert d @ y > 0
        return y / (d @ y)

    return torch.stack([mean, norm, d]), {k: projected(y) for k, y in out.items()}


@lru_cache(maxsize=1)
def plans(m):
    _, _, d = basis(m)[0]
    w = basis(m)[1]
    old = m.model.layers[L].mlp.down_proj.weight[:, CELL].float()
    pool = first(m)
    result = {}
    for parent in (
        "nullbase",
        "nullh",
        "nullwide",
        "nulltight",
        "centerbase",
        "swapbase",
    ):
        g, u, down = pool["echo" + parent]
        installed = old + down.write
        gain = d @ installed.double()
        for key, vec in w.items():
            name = "stopout" + parent + key
            col = (gain * vec).float()
            delta = col - old
            if key == "raw":
                delta = down.write
            result[name] = [
                g.changed(label=name + "_gate"),
                u.changed(label=name + "_up"),
                down.changed(write=delta, label=name + "_down"),
            ]
    return result


def report(m):
    # All non-targets, including unused vocabulary rows.
    a, n, d = basis(m)[0]
    dirs = basis(m)[1]
    mat = torch.stack(list(dirs.values()), dim=1)
    score = torch.cat(
        [((t.double() - a) * n) @ mat for t in m.lm_head.weight.split(4096)]
    )
    assert torch.allclose(score[END], torch.ones_like(score[END]), atol=1e-5)
    score[END] = 0
    results = {}
    for i, (k, v) in enumerate(dirs.items()):
        x = score[:, i]
        results[k] = dict(
            norm=float(v.norm()),
            max=float(x.max()),
            min=float(x.min()),
            rms=float(x.norm() / (len(x) - 1) ** 0.5),
            angle=float(v @ mat[:, 0] / (v.norm() * mat[:, 0].norm())),
            count=int((x.abs() > 0.1).sum()),
        )
    return results


def screen(m, panels):
    out = {}
    names = ["echo" + v for v in ("nullbase", "nullh", "centerbase")]
    opts = {k: first(m)[k] for k in names}
    opts.update(
        {
            k: v
            for k, v in plans(m).items()
            if ("nullbase" in k or k.endswith(("full", "light", "natural")))
            and not k.endswith("raw")
        }
    )
    for panel in panels:
        state = torch.load(cache(panel, "cpu"), weights_only=True)
        meta = state["rows"]
        entries = {}
        for name, ops in [("base", [])] + list(opts.items()):
            z = layer_after(m.model.layers[L], state["mid"], ops)
            x = torch.cat(
                [measure(m.lm_head(m.model.norm(t)), END) for t in z.split(24)]
            )
            if name == "base":
                assert torch.equal(x, state["score"])
            entries[name] = x
        ok = state["score"][:, 1] == torch.tensor([r["nxt"] for r in meta])
        result = {}
        for name, z in entries.items():
            s = {}
            for key in ("needed", "excess", "quiet", "all"):
                mask = torch.tensor(
                    [
                        key == "all"
                        or key
                        == (
                            "needed"
                            if a["expected"]
                            else ("excess" if a["call"] else "quiet")
                        )
                        for a in meta
                    ]
                )
                end = z[:, 1] == END
                moved = z[:, 1] != state["score"][:, 1]
                collision = moved & ~end
                s[key] = dict(
                    n=int(mask.sum()),
                    stop=int((end & mask).sum()),
                    changed=int((moved & mask).sum()),
                    other=int((collision & mask).sum()),
                    verified=int((mask & ok).sum()),
                    vstop=int((end & mask & ok).sum()),
                    vother=int((collision & mask & ok).sum()),
                )
            result[name] = s
            print(
                panel,
                name,
                s["all"]["other"],
                *[s[k]["stop"] for k in ("excess", "needed", "quiet")],
                flush=True
            )
        out[panel] = dict(
            rows=meta,
            measure={k: v.tolist() for k, v in entries.items()},
            summary=result,
        )
    return out


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="*")
    a = ap.parse_args()
    m = model_at()
    study = report(m)
    print(study, flush=True)
    save(OUT / "echo-vocabulary.json", study)
    if a.panels:
        save(
            OUT / ("echo-turn-write-" + "-".join(a.panels) + ".json"),
            screen(m, a.panels),
        )


if __name__ == "__main__":
    main()
