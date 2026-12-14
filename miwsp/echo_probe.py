"""Is the signed decision still accessible at the end of a factual sentence?

Use independent matched prompts. Prefix cache ends immediately before
the tool/no-tool decision. Compute it and an entire statement at once.
Repeat exactly the same continuation with just its boundary write
replaced, or removed. Capture at the last layer for direct read tests.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json
from .common import torch, WORK, model_at
from .replay import Replay
from .echo_turn import reload, END
from .offtarget import measure
from .role_trace import intervene
from .stimuli import resources
from .weights import variant, read

TAG = "stage-steady"


def endings(p, style):
    tk, fmt = resources()
    texts = []
    for c in p.cases:
        data = json.loads(c.messages[-1]["content"])
        (key,) = data
        a = data[key]
        text = f"The {key} is {a}" if style < 2 else f'The {key} is "{a}"'
        if style >= 4:
            text = f"I found the {key} to be {a}"
        texts.append(c.prompt(fmt) + text + [".", ".\n\n"][style % 2])
    ids = tk(texts, add_special_tokens=False).input_ids
    tokens = []
    for j, row in enumerate(ids):
        n = int(p.inputs["attention_mask"][j].sum())
        assert row[:n] == p.inputs["input_ids"][j, -n:].tolist()
        tokens.append(row[n - 1 :])
    assert tokens[::2] == tokens[1::2]
    return tokens


def collect(m, p, operations, style):
    ext = endings(p, style)
    b = m.model.layers[17].mlp
    l = m.model.layers[27]
    z = defaultdict(list)
    order = []
    for length in sorted(set(map(len, ext))):
        items = [j for j, t in enumerate(ext) if len(t) == length]
        for start in range(0, len(items), 24):
            idx = torch.tensor(items[start : start + 24])
            order.extend(idx.tolist())
            assert torch.equal(idx[::2] ^ 1, idx[1::2])
            seq = dict(
                input_ids=torch.tensor([ext[j] for j in idx]),
                attention_mask=torch.cat(
                    [
                        p.inputs["attention_mask"][idx],
                        torch.ones((len(idx), length - 1), dtype=torch.long),
                    ],
                    1,
                ),
                position_ids=p.inputs["position_ids"][idx, -1:]
                + torch.arange(length)[None],
            )
            r = {}
            for mode in ("base", "all", "remove", "partner"):

                def first(mod, inputs, y):
                    if mode in ("base", "all"):
                        r[mode] = y[:, 0].clone()
                        return y
                    old = r["base"].float()
                    d = r["all"].float() - old
                    t = y.clone()
                    if mode == "partner":
                        old = old + d[torch.arange(len(d)) ^ 1]
                    t[:, 0] = old.to(y)
                    return t

                def collect(mod, inputs, y):
                    z[mode + "_read"].append(y[:, [0, -1]].clone())

                def residual(mod, inputs, y):
                    z[mode + "_res"].append(y[:, -1].clone())

                with variant(m, operations if mode != "base" else []):
                    with intervene(
                        [
                            (b, first),
                            (l.post_attention_layernorm, collect),
                            (l, residual),
                        ]
                    ):
                        result = m.model(
                            **seq, past_key_values=reload(p, idx), use_cache=True
                        ).last_hidden_state
                logits = m.lm_head(result[:, -1])
                z[mode + "_z"].append(measure(logits, END).cpu())
    reverse = torch.tensor(order).argsort()
    assert len(reverse) == 96
    return {key: torch.cat(v)[reverse] for key, v in z.items()}


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("split", choices=["source", "dev"])
    ap.add_argument("--styles", nargs="+", type=int, default=[0, 1, 2, 3])
    a = ap.parse_args()
    m = model_at()
    ops = read(WORK / "plans" / TAG)
    t = perf_counter()
    for style in a.styles:
        for i in range(4):
            tag = f"cube-{a.split}-{i}"
            dest = WORK / f"echo-{TAG}-{a.split}-{style}-{i}.pt"
            if dest.exists():
                continue
            p = Replay(m, tag)
            result = collect(m, p, ops, style)
            torch.save(result, dest.with_suffix(".tmp"))
            dest.with_suffix(".tmp").replace(dest)
            z = result["all_z"]
            print(
                dest.name,
                z.shape,
                round(float(z[:, 0].mean()), 3),
                round(perf_counter() - t, 1),
                flush=True,
            )
            del p


if __name__ == "__main__":
    main()
