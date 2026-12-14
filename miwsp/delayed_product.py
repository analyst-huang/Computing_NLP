"""Find where the K x V interaction enters the delayed stop decision.

Use the exact four cached boundary contrasts in echo_transport again.
Save a small pre-MLP slice to run a controlled last-position factorial.
The last MLP cannot influence any later position, since cached K/V at
that layer have already been computed. Compare no cell, a cell clamped
to the recipient, the donor product only, or only one of gate and up.
"""

from argparse import ArgumentParser
from time import perf_counter
from collections import defaultdict
import json
from .common import OUT, WORK, save, torch, model_at
from .echo_transport import (
    bifurcation,
    reload,
    project,
    alternate,
    combo,
    LAYERS,
    hybrid,
    END,
    Replay,
    variant,
    read,
    endings,
    intervene,
)
from .offtarget import measure
from .carrier_interaction import compare, rows
from .free import fingerprint

ARMS = ("own", "keys", "values", "partner")
TAG = "stage-restartnullbase"
TWO = "stage-goalmenuhigh10"
STYLE = 3


def filename(j):
    return WORK / f"carry-mid-{TAG}-{j}-{STYLE}.pt"


def gather(m, k):
    tag = f"cube-dev-{k}"
    p = Replay(m, tag)
    ext = endings(p, STYLE)
    ops = read(WORK / "plans" / TAG)
    b = m.model.layers[17].mlp
    ln = m.model.layers[27].post_attention_layernorm
    accum = defaultdict(list)
    order = []
    now = perf_counter()
    reference = json.loads((OUT / f"echo-kv-dev-{k}-{STYLE}-layers.json").read_text())
    assert reference["tag"] == TAG
    for length in sorted(set(map(len, ext))):
        ids = [j for j, v in enumerate(ext) if len(v) == length]
        for start in range(0, len(ids), 16):
            idx = torch.tensor(ids[start : start + 16])
            assert torch.equal(idx[::2] ^ 1, idx[1::2])
            order.extend(idx.tolist())
            orig = []

            def keep(mod, args, y):
                orig.append(y)

            seq = bifurcation(m, p, idx)
            with intervene([(b, keep)]):
                project(m, seq, reload(p, idx))
            z = torch.tensor([ext[j][1:] for j in idx])
            n, r = z.shape
            x = p.inputs
            more = dict(
                input_ids=z,
                attention_mask=torch.cat(
                    [x["attention_mask"][idx], torch.ones((n, r), dtype=torch.long)], 1
                ),
                position_ids=x["position_ids"][idx, -1:] + 1 + torch.arange(r)[None],
            )
            with variant(m, ops):
                c = alternate(m, seq, idx, p, orig[0])
                for name in ARMS:
                    if name in c:
                        buf = hybrid(c[name], c[name], [])
                    else:
                        buf = hybrid(c["own"], c["partner"], combo(LAYERS, (name,)))
                    mid = []

                    def see(u, args, y):
                        mid.append(args[0][:, -1].clone())

                    with intervene([(ln, see)]):
                        out = project(m, more, buf)
                        logits = m.lm_head(out.last_hidden_state[:, -1])
                    assert len(mid) == 1
                    probe = measure(logits, END)
                    truth = torch.tensor(reference["actual"][name])[idx, :2]
                    assert torch.equal(probe, truth), (
                        k,
                        name,
                        len(order),
                        int((probe != truth).sum()),
                    )
                    accum[name].append(mid[0])
                del c
            print(tag, len(order), round(perf_counter() - now, 1), flush=True)
    undo = torch.tensor(order).argsort()
    data = {a: torch.cat(v)[undo] for a, v in accum.items()}
    assert len(order) == 96
    dest = filename(k)
    torch.save(data, dest.with_suffix(".tmp"))
    dest.with_suffix(".tmp").replace(dest)


def trial(m, tag, x, ref):
    b = m.model.layers[27]
    ops = [u for u in read(WORK / "plans" / tag) if u.layer == 27]
    cells = [u.row for u in ops if u.op == "up"]
    assert cells == ([642] if tag == TAG else [642, 2150])
    signal = defaultdict(list)
    for op in ops:
        assert op.op in ("up", "down", "gate")
    n = x.shape[1]
    with variant(m, ops):
        for start in range(0, n, 16):
            idx = slice(start, start + 16)
            mid = x[:, idx]
            v = b.post_attention_layernorm(mid)
            g = b.mlp.gate_proj(v)
            u = b.mlp.up_proj(v)
            a = b.mlp.act_fn(g)
            z = a * u
            true = mid + b.mlp.down_proj(z)

            def same(q):
                return q[:1].expand_as(q)

            def shadow(value):
                t = z.clone()
                t[:, :, cells] = value[:, :, cells]
                return mid + b.mlp.down_proj(t)

            h = z.clone()
            h[:, :, cells] = 0
            direct = mid + b.mlp.down_proj(h)
            mixed = same(z).clone()
            mixed[:, :, cells] = z[:, :, cells]
            other = same(mid) + b.mlp.down_proj(mixed)

            # Knock out just the second finite difference of the
            # product, or of the two input wires before the SiLU.
            def without_interaction(v):
                r = v.clone()
                r[3, :, cells] = (
                    v[1, :, cells].float()
                    + v[2, :, cells].float()
                    - v[0, :, cells].float()
                ).to(v)
                return r

            no_product = shadow(without_interaction(z))
            no_input = shadow(
                b.mlp.act_fn(without_interaction(g)) * without_interaction(u)
            )
            for name, t in {
                "actual": true,
                "remove": direct,
                "clamp": shadow(same(z)),
                "product_only": other,
                "gate_only": shadow(a * same(u)),
                "up_only": shadow(same(a) * u),
                "additive_product": no_product,
                "additive_inputs": no_input,
            }.items():
                logits = m.lm_head(m.model.norm(t))
                score = measure(logits.flatten(0, 1), END).view(*t.shape[:2], 2)
                signal[name].append(score.clone())
                if name == "actual":
                    test = mid + b.mlp(v)
                    assert torch.equal(t, test)
                    if tag == TAG:
                        assert torch.equal(score, ref[:, idx, :2])
                        assert torch.equal(
                            g[:, :, 642], ref[:, idx, 3]
                        ) and torch.equal(u[:, :, 642], ref[:, idx, 4])
    values = {k: torch.cat(v, 1).double() for k, v in signal.items()}
    sign = 1.0 - 2 * (torch.arange(n) % 2).double()
    out = {}
    for k, q in values.items():
        end = q[:, :, 1] == END
        out[k] = dict(
            margin=compare(q[:, :, 0] * sign, ["K", "V"]),
            end=compare(end.double() * sign, ["K", "V"]),
            stopped=end.sum(1).tolist(),
            flipped=int((end[0] != end[-1]).sum()),
            top_change=int((q[0, :, 1] != q[-1, :, 1]).sum()),
        )
        f = out[k]["margin"]["mobius"]
        print(
            tag,
            k,
            round(f["net"]["mean"], 3),
            round(f["K+V"]["mean_abs"], 3),
            out[k]["flipped"],
            out[k]["stopped"],
            flush=True,
        )
    return dict(
        summary=out, cells=cells, actual={k: q.tolist() for k, q in values.items()}
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--gather", action="store_true")
    ap.add_argument("--tag", nargs="+", default=[TAG, TWO])
    opt = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    if opt.gather:
        for i in range(4):
            if not filename(i).exists():
                gather(m, i)
            assert f == fingerprint(m)
    cache = [torch.load(filename(j), weights_only=True) for j in range(4)]
    x = torch.stack([torch.cat([k[t] for k in cache]) for t in ARMS])
    ref = rows()
    truth = torch.stack([ref[s] for s in ARMS])
    for tag in opt.tag:
        assert tag in (TAG, TWO)
        v = trial(m, tag, x, truth)
        assert fingerprint(m) == f
        save(
            OUT / f"echo-mediation-{tag}.json",
            dict(
                columns=ARMS,
                reference=TAG,
                alternate=tag,
                n=len(x[0]),
                style=STYLE,
                **v,
            ),
        )


if __name__ == "__main__":
    main()
