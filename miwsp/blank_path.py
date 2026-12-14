"""Disentangle the field cue, mandatory scope and path through W_down.

Cross No/Yes with absence or presence of a required identifier. Rank
units by contribution to the *interaction* on construction services.
Test fixed ranks on untouched development contexts without gradients.
The earlier-layer direct path keeps all intervening writes fixed.
"""

from argparse import ArgumentParser
import torch.nn.functional as F
from .common import OUT, model_at, torch, save
from .blank_gate import observed, EMPTY, FULL


def axes(m):
    lm = m.lm_head.weight
    return ((lm[EMPTY].float() - lm[FULL].float()) * m.model.norm.weight.float()).cpu()


def cells(m, x, i):
    b = m.model.layers[i].mlp
    h = x["x" + str(i)]
    g = b.gate_proj(h)
    u = b.up_proj(h)
    return g, u


def triplet(z):
    r = z.view(24, 10, -1)
    return r[:, 0] - r[:, 1], r[:, 8] - r[:, 9], r[:, 2] - r[:, 3]


def selection(m, i):
    d = observed("source")
    g, u = cells(m, d, i)
    z = (F.silu(g) * u).float()
    b = m.model.layers[i].mlp
    vec = axes(m)
    rms = (d["mid27"] + d["out"]).float().square().mean(1).sqrt().median()
    w = b.down_proj.weight.float().T @ vec / rms
    question, required, statement = [a.mean(0) * w for a in triplet(z)]
    cross = question - required
    pick = lambda v: v.argsort(descending=True, stable=True)
    alt = torch.randperm(len(cross), generator=torch.Generator().manual_seed(17321 + i))
    choices = {
        **{"interaction" + str(k): pick(cross)[:k] for k in (1, 8, 32)},
        "question32": pick(question)[:32],
        "required32": pick(required)[:32],
        "negative32": pick(-cross)[:32],
        "random32": alt[:32],
    }
    measures = {
        name: {
            k: float(v[ind].sum())
            for k, v in [
                ("question", question),
                ("required", required),
                ("statement", statement),
                ("difference", cross),
            ]
        }
        for name, ind in choices.items()
    }
    return choices, measures


def donor_mask():
    # Every group of ten keeps service, value and catalogue size fixed.
    j = torch.arange(240)
    x = j.clone()
    for q in (0, 1, 2, 3, 8, 9):
        x[q::10] = j[q::10] ^ 1
    return x


def metrics(scores):
    ref = scores["self"]
    reference = ref[:, 1] == EMPTY
    want = reference != reference[donor_mask()]
    out = {}
    for label, q in scores.items():
        call = q[:, 1] == EMPTY
        d = call != reference
        gap = q[:, 2]
        r = {}
        for name, start in (("question", 0), ("required", 8), ("statement", 2)):
            ids = torch.arange(24)[:, None] * 10 + torch.tensor([start, start + 1])
            v = gap[ids]
            qa = call[ids]
            f = d[ids]
            valid = want[ids]
            r[name] = dict(
                no=int(qa[:, 0].sum()),
                yes=int(qa[:, 1].sum()),
                both=int(f.all(1).sum()),
                flips=int(f.sum()),
                natural=int((f & valid).sum()),
                extra=int((f & ~valid).sum()),
                contrast=float((v[:, 0] - v[:, 1]).mean()),
                change=float((gap[ids] - ref[ids, 2]).abs().mean()),
            )
        r["interaction"] = r["question"]["contrast"] - r["required"]["contrast"]
        out[label] = r
    return out


@torch.inference_mode()
def study(m, i, split):
    selected, estimated = selection(m, i)
    d = observed(split)
    mid = d["mid27"]
    last = m.model.layers[27]
    g, u = cells(m, d, i)
    weight = m.model.layers[i].mlp.down_proj.weight
    z = F.silu(g) * u
    scorer = {}
    foil = donor_mask()
    assert torch.equal(foil[foil], torch.arange(len(foil)))

    def read(label, y):
        q = m.lm_head(m.model.norm(y))
        x = q[:, EMPTY].float()
        r = torch.maximum(q[:, :EMPTY].amax(1), q[:, EMPTY + 1 :].amax(1)).float()
        scorer[label] = torch.stack(
            (x - r, q.argmax(1).float(), x - q[:, FULL].float()), 1
        )

    clean = mid + d["out"]
    assert torch.equal(last.mlp(last.post_attention_layernorm(mid)), d["out"])
    read("self", clean)
    read("whole", clean[foil])
    assert torch.equal(scorer["self"][:, :2], d["decision"])
    assert torch.equal(scorer["self"][:, 2], d["gap"])
    for key, idx in {**selected, "all": torch.arange(g.size(1))}.items():
        for item in (
            ("both", "gate", "up", "rest")
            if key == "interaction32"
            else ("both", "gate", "up") if key == "all" else ("both",)
        ):
            if item == "rest":
                keep = torch.tensor(
                    [k for k in range(g.shape[1]) if k not in set(idx.tolist())]
                )
            else:
                keep = idx
            a, b = g.clone(), u.clone()
            if item != "up":
                a[:, keep] = g[foil][:, keep]
            if item != "gate":
                b[:, keep] = u[foil][:, keep]
            c = F.silu(a) * b
            label = key + "_" + item
            if i == 27:
                read(label, mid + F.linear(c, weight))
            else:
                if key == "all":
                    delta = F.linear(c, weight).float() - F.linear(z, weight).float()
                else:
                    delta = (c[:, keep].float() - z[:, keep].float()) @ weight[
                        :, keep
                    ].float().T
                after = (mid.float() + delta).to(mid)
                v = last.mlp(last.post_attention_layernorm(after))
                read(label, after + v)
                if (
                    key == "interaction32"
                    and item == "both"
                    or key == "all"
                    and item == "both"
                ):
                    read(label + "_skip", after + d["out"])
                    read(label + "_mlp", mid + v)
    result = dict(
        selected={k: v.tolist() for k, v in selected.items()},
        source=estimated,
        scores=metrics(scorer),
        measured={k: v.tolist() for k, v in scorer.items()},
        direct_to_27=i != 27,
        verified=True,
        split=split,
    )
    save(OUT / f"blank-path-{split}-{i}.json", result)
    print(
        i,
        [
            (
                k,
                round(v["interaction"], 2),
                v["question"]["flips"],
                v["required"]["flips"],
            )
            for k, v in result["scores"].items()
        ],
        flush=True,
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--split", choices=["source", "dev"], default="dev")
    a = ap.parse_args()
    assert not (OUT / "LOCK.json").exists()
    m = model_at()
    for i in (27, 20):
        study(m, i, a.split)
