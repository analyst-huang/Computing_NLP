"""Last-layer probes. Match base top-1 and margins before every comparison."""

from argparse import ArgumentParser
from collections import defaultdict
import torch.nn.functional as F
from .common import model_at, OUT, WORK, save, torch
from .round3 import plans as round3
from .weights import patched


def layer_after(b, mid, ops):
    def weight(op):
        name = f"model.layers.27.mlp.{op}_proj.weight"
        return patched(getattr(b.mlp, op + "_proj").weight, name, ops)

    h = b.post_attention_layernorm(mid)
    g = F.linear(h, weight("gate"))
    u = F.linear(h, weight("up"))
    z = b.mlp.act_fn(g) * u
    return mid + F.linear(z, weight("down"))


def measure(logits, y):
    goal = logits[:, y].float()
    alt = torch.maximum(logits[:, :y].amax(-1), logits[:, y + 1 :].amax(-1)).float()
    return torch.stack((goal - alt, logits.argmax(-1).float()), dim=-1)


def summary(base, edited, d, y):
    groups = defaultdict(list)
    for j, g in enumerate(d["groups"]):
        groups["all"].append(j)
        groups["positive" if d["wants"][j] else "negative"].append(j)
        groups[g].append(j)
    answer = {}
    for key, idx in groups.items():
        ok = d["wants"][idx] == edited[idx, 1].eq(y)
        was = d["wants"][idx] == base[idx, 1].eq(y)
        step = edited[idx, 0] - base[idx, 0]
        answer[key] = dict(
            n=len(idx),
            before=int(was.sum()),
            after=int(ok.sum()),
            gain=int((ok & ~was).sum()),
            loss=int((~ok & was).sum()),
            margin=float(base[idx, 0].mean()),
            shift=float(step.mean()),
            minimum=float(step.min()),
            maximum=float(step.max()),
        )
    return answer


@torch.inference_mode()
def check(model, task, split, experiments, name):
    d = torch.load(WORK / f"stress-{task}-{split}.pt", weights_only=True, mmap=True)
    assert d["task"] == task
    y = 151645 if task == "timing" else 151657
    b = model.model.layers[27]
    base = measure(d["scores"], y)
    r = {}
    for key, ops in {"base": [], **experiments}.items():
        assert all(x.layer == 27 and x.op in ("gate", "up", "down") for x in ops)
        post = layer_after(b, d["mid"], ops)
        # The original strided slice invokes a different CPU matvec. Use
        # batched BF16 for the screen and recheck near ties point by point.
        logits = model.lm_head(model.model.norm(post))
        if key == "base":
            assert torch.equal(post, d["post"])
            error = (logits.float() - d["scores"].float()).abs()
            compare = measure(logits, y)
            label = f"{task}-{split}"
            save(
                OUT / f"stress-replay-{label}.json",
                dict(
                    n=len(post),
                    max_vocab_error=float(error.max()),
                    mean_vocab_error=float(error.mean()),
                    entries=error.numel(),
                    unequal=int(error.count_nonzero()),
                    max_margin_error=float((compare[:, 0] - base[:, 0]).abs().max()),
                    top_changed=int((compare[:, 1] != base[:, 1]).sum()),
                ),
            )
            assert error.max() <= 0.25 and (compare[:, 1] == base[:, 1]).all()
            assert (compare[:, 0] - base[:, 0]).abs().max() <= 0.125
        tie = measure(logits, y)[:, 0].abs() <= 0.375
        if tie.any():
            # Single-vector GEMV matches the original noncontiguous CPU result.
            logits[tie] = torch.cat(
                [model.lm_head(model.model.norm(h)) for h in post[tie].split(1)]
            )
        result = measure(logits, y)
        table = summary(base, result, d, y)
        r[key] = table
        a = table["all"]
        print(
            task,
            split,
            key,
            a["before"],
            "->",
            a["after"],
            a["gain"],
            a["loss"],
            flush=True,
        )
    save(OUT / f"offtarget-{name}-{task}-{split}.json", r)
    return r


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("task", choices=["timing", "condition"])
    ap.add_argument("--split", default="dev")
    ap.add_argument("--round", type=int, default=3)
    a = ap.parse_args()
    m = model_at()
    if a.round == 3:
        trials = round3(m)
        prefix = "round3" + ("Tu" if a.task == "timing" else "Cu")
        trials = {k: v for k, v in trials.items() if k.startswith(prefix)}
    else:
        from .selective import plans as selective

        trials = selective(m)
    check(m, a.task, a.split, trials, "round" + str(a.round))
