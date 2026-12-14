"""How much of the initial decision survives when the reply starts with prose?

Append a factual sentence which restates only the tool output and contains
no requested action. Restore the original block-17 MLP except at delivery
of the boundary token, or edit only later positions. Test fixed histories,
not new generation. Cached history strictly before that token stays original.
"""

from argparse import ArgumentParser
from collections import Counter, defaultdict
from time import perf_counter
from transformers import DynamicCache
import json
from .common import OUT, WORK, save, model_at, torch
from .stimuli import resources
from .replay import Replay
from .weights import variant, read

END = 151645
BEGIN = 151657


def examples(p):
    tk, fmt = resources()
    stems = []
    for c in p.cases:
        data = json.loads(c.messages[-1]["content"])
        (key,) = data
        stems.append(c.prompt(fmt) + f"The {key} is {data[key]}")
    plain = tk([h + "." for h in stems], add_special_tokens=False).input_ids
    skip = tk([h + ".\n\n" for h in stems], add_special_tokens=False).input_ids
    assert all(
        a[:-1] == b[:-1] and a[-1] != b[-1] for a, b in zip(plain, skip, strict=True)
    )
    # Keep the left padding of the original cache. The ending position
    # is allowed to vary, hence group by extension size.
    length = p.inputs["attention_mask"].sum(1)
    suffix = []
    for j, row in enumerate(plain):
        assert row[: length[j]] == p.inputs["input_ids"][j, -length[j] :].tolist()
        suffix.append(len(row) - int(length[j]))
    assert suffix[::2] == suffix[1::2]
    return [plain, skip], suffix


def reload(p, idx):
    h = DynamicCache(config=p.model.config)
    for j, (k, v) in enumerate(p.kv):
        h.update(k[idx], v[idx], j)
    return h


def summarize(z, target, active):
    top, idx = z.max(-1)
    t = z[:, target].float()
    rival = torch.maximum(z[:, :target].amax(1), z[:, target + 1 :].amax(1)).float()
    other = z[:, BEGIN if target == END else END].float()
    margin = t - rival
    want = active if target == BEGIN else ~active
    return torch.stack(
        [idx.float(), margin, (idx == target).eq(want).float(), t - other], 1
    )


def report(data, target):
    report = {}
    b = data["base"]
    action = torch.arange(len(b)) % 2 == 0
    for name, t in data.items():
        correct = t[:, 2] > 0
        delta = (t - b)[:, 1]
        sign = action if target == BEGIN else ~action
        report[name] = dict(
            n=len(b),
            correct=int(correct.sum()),
            target=int((t[:, 0] == target).sum()),
            hits=int(((t[:, 0] == target) & sign).sum()),
            false=int(((t[:, 0] == target) & ~sign).sum()),
            top=Counter(t[:, 0].long().tolist()).most_common(6),
            flip=int((t[:, 2] != b[:, 2]).sum()),
            change=int((t[:, 0] != b[:, 0]).sum()),
            shift=float((delta * (2 * sign.float() - 1)).mean()),
            absolute=float(delta.abs().mean()),
            pair=float((t[::2, 1] - t[1::2, 1]).mean()),
        )
    return report


def trial(model, p, ops, which, span, ids, suffix):
    b = model.model.layers[17].mlp
    target = END if which == 0 else BEGIN
    order = []
    meter = defaultdict(list)
    initial = defaultdict(list)
    for k in sorted(set(suffix)):
        values = [j for j, t in enumerate(suffix) if t == k]
        for j in range(0, len(values), span):
            a = values[j : j + span]
            idx = torch.tensor(a)
            order += a
            assert torch.equal(idx[::2] ^ 1, idx[1::2])
            e = {
                key: torch.tensor([ids[u][-(k + 1) :] for u in a])
                for key in ["input_ids"]
            }
            e["attention_mask"] = torch.cat(
                [
                    p.inputs["attention_mask"][idx],
                    torch.ones(len(a), k, dtype=torch.long),
                ],
                -1,
            )
            e["position_ids"] = (
                p.inputs["position_ids"][idx, -1:] + torch.arange(k + 1)[None]
            )
            assert torch.equal(e["input_ids"][:, 0], p.inputs["input_ids"][idx, -1])
            assert torch.equal(e["attention_mask"][::2], e["attention_mask"][1::2])
            z = {}

            def run(name, hook):
                handle = b.register_forward_hook(hook)
                try:
                    h = model.model(
                        **e, past_key_values=reload(p, idx), use_cache=True
                    ).last_hidden_state[:, [0, -1]]
                    scores = model.lm_head(h)
                finally:
                    handle.remove()
                act = idx % 2 == 0
                meter[name].append(summarize(scores[:, 1], target, act))
                initial[name].append(summarize(scores[:, 0], BEGIN, act))
                return scores

            def reference(mod, args, y):
                z["old"] = y.clone()
                return y

            def edited(mod, args, y):
                z["new"] = y.clone()
                return y

            ref = run("base", reference)
            with variant(model, ops):
                changed = run("all", edited)
                assert not torch.equal(z["old"], z["new"])
                for name in ("boundary", "later", "partner", "restore"):

                    def move(mod, args, y):
                        assert torch.equal(z["new"], y)
                        if name == "restore":
                            return z["old"]
                        out = (y if name == "later" else z["old"]).clone()
                        if name == "later":
                            out[:, 0] = z["old"][:, 0]
                        elif name == "boundary":
                            out[:, 0] = y[:, 0]
                        else:
                            # Swap only the incremental MLP write from
                            # the row with the condition word reversed.
                            d = y[:, 0].float() - z["old"][:, 0].float()
                            out[:, 0] = (
                                out[:, 0].float() + d[torch.arange(len(idx)) ^ 1]
                            ).to(out)
                        return out

                    u = run(name, move)
                    if name == "restore":
                        assert torch.equal(u, ref)
                    if name == "boundary":
                        assert torch.equal(u[:, 0], changed[:, 0])
                    if name == "later":
                        assert torch.equal(u[:, 0], ref[:, 0])

    def pack(v, target):
        undo = torch.tensor(order).argsort()
        t = {k: torch.cat(x)[undo] for k, x in v.items()}
        return dict(
            summary=report(t, target), measure={k: x.tolist() for k, x in t.items()}
        )

    return dict(
        boundary=pack(initial, BEGIN),
        later=pack(meter, target),
        target=target,
        identity=True,
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("split", choices=["source", "dev"])
    ap.add_argument("--styles", type=int, nargs="+", default=[2, 3, 0, 1])
    ap.add_argument("--tag", default="stage-fence")
    args = ap.parse_args()
    m = model_at()
    ops = read(WORK / "plans" / args.tag)
    assert {op.layer for op in ops} == {17}
    start = perf_counter()
    for style in args.styles:
        p = Replay(m, f"cube-{args.split}-{style}")
        ids, k = examples(p)
        for j, rows in enumerate(ids):
            data = trial(m, p, ops, j, 16, rows, k)
            save(OUT / f"echo-{args.tag}-{args.split}-{style}-{j}.json", data)
            print(
                style,
                j,
                [
                    (key, r["correct"], r["target"], r["flip"], round(r["shift"], 2))
                    for key, r in data["later"]["summary"].items()
                ],
                round(perf_counter() - start, 1),
                flush=True,
            )
        del p


if __name__ == "__main__":
    main()
