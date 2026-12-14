"""Program one V slice on the measured path into four comparison readers.

Read a balanced LV contrast at LN1 through actual attention on the
construction set. Write through the column block W_O of one head.
Constrain the direct paths to the other latent variables and to the
neighbor that physically shares this V. Does the modification also work
when written into W_V and active everywhere? Test full-generation controls.
"""

from functools import lru_cache
from .common import OUT, WORK, torch, model_at, save
from .weights import Piece, read, variant
from .offset_writers import I, CELLS, STAGE
from .offset_incoming import path
from .value_sources import new_cache, contract
from .directions import project
from .geometry import conditional
from .literal_modes import basis, analyze
from .native import samples


@lru_cache(maxsize=2)
def encoded(tag):
    return torch.load(new_cache(tag), weights_only=True, mmap=True)


@lru_cache(maxsize=1)
def spectrum():
    a = samples(I, "ln1")
    S = torch.zeros(2048, 2048, dtype=torch.float64)
    g = []
    for k, v in a.items():
        x = v.double()
        S += x.T @ x / len(x)
        g.append(v.float().mean(0))
    w, u = torch.linalg.eigh(S)
    return (w.flip(0).clamp_min(0), u.flip(1).T.contiguous()), g


@lru_cache(maxsize=48)
def contrast(head, kind, level, mode):
    x = encoded("source")[kind][:, head].view(24, 16, 2048)
    sys = basis()
    terms = {k: torch.einsum("bth,t->bh", x, s) / 16 for k, s in sys.items()}
    d = terms["LV"].mean(0)
    spec, g = spectrum()
    protect = g + [terms["LV"][:12].mean(0) - d]
    for k, x in terms.items():
        if k == "LV":
            continue
        if k == "mean" or (level == "all" and k in ("L", "V", "F", "P")):
            protect += list(x)
        else:
            protect += [q.mean(0) for q in x.chunk(2)]
    t = conditional(d, protect, spec, mode)
    assert abs(d @ t - 1) < 0.001 and (torch.stack(protect) @ t).abs().max() < 0.001
    return t


@lru_cache(maxsize=8)
def write(m, j):
    layer = m.model.layers[I]
    op = layer.self_attn.o_proj.weight.float()
    ln = layer.post_attention_layernorm
    from .role_router import steady

    with variant(m, steady(m)):
        mlp = layer.mlp
        g = mlp.gate_proj.weight[[3576, 6053, 872, 5631, *CELLS]].float()
        u = mlp.up_proj.weight[[3576, CELLS[0]]].float()

    # Use one old up and the eight gate rows as guards. The eight gates
    # are combinations of at most six independent intended directions.
    # Include their small BF16 departures in the null-space calculation.
    def through(h, rows):
        return (rows * ln.weight.float()) @ op[:, 128 * h : 128 * (h + 1)]

    target = through(j, u[-1:])[0] / 4
    bg = through(j, torch.cat([g, u[:1]]))
    other = through(j ^ 1, torch.cat([g, u]))
    direction = project(target, list(torch.cat([bg, other])))
    assert abs(target @ direction - 1) < 1e-4
    assert max(float((v @ direction).abs().max()) for v in (bg, other)) < 1e-3
    assert torch.allclose(target, contract(m, rebuilt=True)[0][j], atol=2e-5)
    return direction


@lru_cache(maxsize=1)
def plans(m):
    pool = {}
    for j in (1, 9, 0, 2):
        w = write(m, j)
        for kind, short in (("effective", "e"), ("independent", "v")):
            for level in ("base", "all"):
                for mode in ("soft128", "soft512"):
                    r = contrast(j, kind, level, mode)
                    for s, c in ((0.25, "q"), (0.5, "h"), (1.0, "f"), (-0.5, "n")):
                        name = f"vport{j}{short}{level}{mode[4:]}{c}"
                        pool[name] = [Piece(name, I, "v", w, r, s, row=128 * (j // 2))]
    # Same compiled contrast with sign reversed or one factor permuted.
    using = pool["vport1ebase512f"][0]
    gen = torch.Generator().manual_seed(74265)
    for name, op in (
        ("vportr", using.changed(scale=-1.0)),
        (
            "vportp",
            using.changed(write=using.write[torch.randperm(128, generator=gen)]),
        ),
        ("vportu", using.changed(read=using.read[torch.randperm(2048, generator=gen)])),
    ):
        pool[name] = [op.changed(label=name)]
    return pool


@lru_cache(maxsize=2)
def signals(m, tag):
    edge, _ = contract(m)
    x = torch.load(path(tag), weights_only=True, mmap=True)
    u = encoded(tag)
    assert torch.equal(edge, u["edge"])
    ln = x["normalized"].float()
    with variant(m, read(WORK / "plans" / STAGE)):
        prior = ln @ m.model.layers[I].mlp.up_proj.weight[CELLS[0]].float() / 4
    return edge, prior, u["effective"]


def responses(m, plans_):
    param = m.model.layers[I].self_attn.v_proj.weight
    ref = samples(I, "ln1")
    source = signals(m, "source")
    dev = signals(m, "dev")
    result = {}
    for name, ops in plans_.items():
        (op,) = ops
        j = int(name[5]) if name[5].isdigit() else 1
        assert op.row == (j // 2) * 128
        # same specified outer product and BF16 re-cast as the deployable code
        weight = param[op.region]
        x = weight.clone()
        op.changed(row=0).apply(x)
        delta = x.float() - weight.float()
        info = dict(
            fro=float(delta.norm()),
            relative=float(delta.norm() / weight.float().norm()),
            peak=float(delta.abs().max()),
            background={},
        )
        for key, z in ref.items():
            h = z.float()
            pos = (h @ delta.T).norm(dim=1)
            before = (h @ weight.float().T).norm(dim=1)
            info["background"][key] = dict(
                rel=float(pos.norm() / before.norm()), peak=float((pos / before).max())
            )
        for title, (edge, prior, X) in [("source", source), ("dev", dev)]:
            y = [X[:, h] @ (delta.T @ edge[h]) for h in (j, j ^ 1)]
            pred = prior + sum(y)
            stats = analyze(pred, "LV")
            info[title] = dict(
                read=stats,
                other_rms=float(y[1].square().mean().sqrt()),
                new_rms=float(y[0].square().mean().sqrt()),
                change=float((sum(y).view(24, 16) @ basis()["LV"]).mean() / 16),
            )
        result[name] = info
        if name.endswith("h"):
            print(
                name,
                round(info["relative"], 3),
                round(info["source"]["change"], 3),
                round(info["dev"]["change"], 3),
                info["dev"]["read"]["wrong"],
                round(info["dev"]["other_rms"], 4),
                round(info["background"]["plain_reply"]["rel"], 4),
                flush=True,
            )
    return result


if __name__ == "__main__":
    m = model_at()
    z = responses(m, plans(m))
    save(OUT / "value-bridge.json", z)
