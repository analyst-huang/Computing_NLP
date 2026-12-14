"""Which requests should survive a delayed stop?

Cross repeated lookups, tagging and edits with explicit next-step intent.
Observe the original and physical double comparator at t0 and after a
short factual restatement. These controls are not used as target labels.
The first-turn group has no prior result, and is explicitly omitted.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json
from .common import WORK, torch, tensors, model_at
from .free import fingerprint
from .stimuli import SPLIT, resources, service
from .purpose import actions
from .role_trace import intervene
from .physical import input_at
from .suffix_screen import Stored
from .echo_turn import END, BEGIN
from .offtarget import measure


def inputs(split):
    tk, fmt = resources()
    records = []
    for i, c in enumerate(actions(split)):
        if c.group.startswith("goal_first_"):
            continue
        s = service(SPLIT[split][i // 24])
        before = c.prompt(fmt)
        data = json.loads(c.messages[-1]["content"])
        result = data[s.prop]
        lead = f"The {s.prop} of {s.obj} {s.ids[0]} is "
        style = ((i // 24) + (i // 12) % 2) % 4
        end = (str(result) if style < 2 else '"' + str(result) + '"') + [".", ".\n\n"][
            style % 2
        ]
        x = tk.encode(before + lead + end, add_special_tokens=False)
        a = tk.encode(before, add_special_tokens=False)
        assert a == x[: len(a)]
        records.append((c.uid, c.group, x, len(a) - len(x) - 1, style))
    assert len(records) == 216
    return records


def dest(split, device="cpu"):
    return WORK / f"echo-purpose-{split}-{device}.pt"


@torch.inference_mode()
def collect(m, split):
    records = inputs(split)
    s = perf_counter()
    order = sorted(range(len(records)), key=lambda j: len(records[j][2]))
    first = m.model.layers[17]
    last = m.model.layers[27]
    opt = Stored(m, "stage-steady")
    data = defaultdict(list)
    for start in range(0, len(order), 8):
        group = [records[j] for j in order[start : start + 8]]
        idx = torch.arange(len(group), device=m.device)
        pos = torch.tensor([r[3] for r in group], device=m.device)
        seq = tensors([r[2] for r in group], m.device)
        orig, ref = input_at(m, seq, [first, first.post_attention_layernorm])
        data["where"].append(ref[first.post_attention_layernorm][idx, pos].cpu())

        def trial(tag):
            def seen(mod, args, y):
                if mod is last.post_attention_layernorm:
                    data[tag + "_read"].append(y[:, -1].cpu())
                    data[tag + "_mid"].append(args[0][:, -1].cpu())
                elif mod is first.mlp:
                    data[tag + "_write"].append(y[idx, pos].cpu())

            with intervene(
                [(u, seen) for u in (last.post_attention_layernorm, first.mlp)]
            ):
                h, kw = ref[first]
                for b in m.model.layers[17:]:
                    h = b(h, **kw)
            logits = m.lm_head(m.model.norm(h)[:, -1:])
            data[tag + "_stop"].append(measure(logits[:, 0], END).cpu())
            data[tag + "_start"].append(
                measure(m.lm_head(m.model.norm(h)[idx, pos]), BEGIN).cpu()
            )
            return logits[:, 0]

        assert torch.equal(trial("base"), orig)
        with opt.active():
            z = trial("edit")
            if start == 0:
                assert torch.equal(
                    z, m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                )
        if start % 32 == 0:
            print(split, start, len(order), round(perf_counter() - s, 1), flush=True)
        ref.clear()
    rev = torch.tensor(order).argsort()
    out = {k: torch.cat(v)[rev] for k, v in data.items()}
    out["meta"] = [(r[0], r[1], r[3], r[4]) for r in records]
    loc = dest(split, m.device.type)
    torch.save(out, loc.with_suffix(".tmp"))
    loc.with_suffix(".tmp").replace(loc)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    m = model_at(device=a.device)
    old = fingerprint(m)
    for k in a.splits:
        if not dest(k, a.device).exists():
            collect(m, k)
        assert old == fingerprint(m)
