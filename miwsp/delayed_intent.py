"""Why can an unconditional follow-up be lost after a factual answer?

Use all synthetic purpose questions with a prior result. The factual
continuation is kept fixed and has no mention of the intended next step.
Inspect the full EOS decision under physically changed last-block rows,
and how much of the read was already present without the first edit.
"""

from .common import OUT, WORK, model_at, torch, save
from .echo_guard import intent, guard
from .echo_read import reads
from .echo_turn import BEGIN, END
from .offtarget import layer_after, measure
from .weights import read

PROGRAMS = (
    "stage-restartnullbase",
    "stage-capped",
    "stage-phrdensehigh10",
    "stage-goaljointhigh10",
    "stage-goalmenuhigh10",
    "stage-goalmenuhigh20",
    "stage-goalallhigh10",
    "stage-goalmenusharp10",
    "stage-goaltighthigh10",
)


@torch.inference_mode()
def main():
    m = model_at()
    b = m.model.layers[27]
    r, t, u, _ = reads(kind="null")
    w = guard("menu")
    all_results = {}
    for split in ("source", "dev"):
        data = intent(split)

        def calc(x):
            return torch.cat(
                [measure(m.lm_head(m.model.norm(z)), END) for z in x.split(16)]
            )

        def act(tag, arm):
            ops = read(WORK / "plans" / arm) if arm else []
            return calc(
                layer_after(b, data[tag + "_mid"], [o for o in ops if o.layer == 27])
            )

        pool = {}
        for key in ("base", "edit"):
            assert torch.equal(act(key, None), data[key + "_stop"])
            assert torch.equal(
                b.post_attention_layernorm(data[key + "_mid"]), data[key + "_read"]
            )
            pool[key] = data[key + "_read"].float() @ torch.stack([r, t, u, w]).T
        measures = {label: act("edit", label) for label in PROGRAMS}
        groups = {}
        for kind in ("after", "test", "menu"):
            mask = torch.tensor(
                [g.split("_")[1] == kind for _, g, p, s in data["meta"]]
            )
            assert int(mask.sum()) == 72
            g = {}
            for key in ("base", "edit"):
                v = pool[key][mask]
                h = v[:, 0] + 2 * (v[:, 1] - v[:, 2]) - 0.7 * v[:, 2]
                g[key] = dict(
                    start=int((data[key + "_start"][mask, 1] == BEGIN).sum()),
                    end=int((data[key + "_stop"][mask, 1] == END).sum()),
                    shift=float(data[key + "_start"][mask, 0].mean()),
                    above=int((h > 0).sum()),
                    after_guard=int((h > v[:, 3]).sum()),
                    moments=v.mean(0).tolist(),
                )
            g["actual"] = {
                k: int((x[mask, 1] == END).sum()) for k, x in measures.items()
            }
            print(
                split,
                kind,
                [g[k]["start"] for k in pool],
                [round(g[k]["moments"][0], 2) for k in pool],
                [g[k]["above"] for k in pool],
                [g[k]["after_guard"] for k in pool],
                list(g["actual"].values()),
            )
            groups[kind] = g
        all_results[split] = dict(
            groups=groups,
            meta=data["meta"],
            coordinates=["r", "t", "u", "menu"],
            read={k: v.tolist() for k, v in pool.items()},
            score={k: v.tolist() for k, v in measures.items()},
        )
    save(OUT / "echo-protected-intent.json", all_results)


if __name__ == "__main__":
    main()
