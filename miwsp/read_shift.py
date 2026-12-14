"""Transfer of each pre-existing read onto independent wording and controls.

These are first-token observations from the unmodified CPU model. Only local
preactivations are saved. This is not a substitute for generation.
"""

from collections import defaultdict
from argparse import ArgumentParser
from time import perf_counter
from .common import OUT, WORK, torch, tensors, model_at, save
from .transfer import variations
from .stimuli import resources
from .free import cases
from .round8 import read, response
from .offtarget import measure

INVERSE = ("other", "denied", "missing", "chinese")


def prompts(panel):
    if panel == "op_start_source":
        from .opaque import task

        return list(task("source", 0))
    if panel in ("role-source", "role-dev", "clause-source"):
        from .role import role, clauses

        return (
            list(clauses())
            if panel == "clause-source"
            else list(role(panel.split("-")[1]))
        )
    if panel in ("lex-source", "all-source"):
        from .capability import panel as construct

        return construct(
            "paraphrase" if panel == "lex-source" else "available", "source"
        )
    if panel in ("catalog-source", "catalog-dev"):
        from .catalog import requests

        return list(requests(panel.split("-")[1]))
    if panel in ("permission-source", "vary-source"):
        from .permission import passive, vary

        return list(passive("source") if panel == "permission-source" else vary())
    if panel in ("shift-source", "shift-dev"):
        return list(variations(panel.split("-")[1]))
    return list(cases(panel))


@torch.inference_mode()
def record(m, panel, batch=8):
    a = prompts(panel)
    tok, h = resources()
    order = list(range(len(a)))
    if panel == "xdev":
        order.sort(
            key=lambda j: len(tok.encode(a[j].prompt(h), add_special_tokens=False))
        )
    keys = [f"{i}_ln2" for i in (15, 16, 17, 18, 19, 21, 24, 27)] + ["18_ln1"]
    obs = defaultdict(list)
    handles = []
    file = WORK / ("drift-" + panel + ".pt")
    if file.is_file():
        print("present", panel, flush=True)
        return
    start = perf_counter()
    for key in keys:
        layer, kind = key.split("_")
        b = m.model.layers[int(layer)]
        target = b.self_attn.q_proj if kind == "ln1" else b.mlp.gate_proj

        def hook(module, args, k=key):
            obs[k].append(args[0][:, -1].cpu().clone())

        handles.append(target.register_forward_pre_hook(hook))
    try:
        for j in range(0, len(a), batch):
            z = [a[k] for k in order[j : j + batch]]
            x = tensors(
                [tok.encode(c.prompt(h), add_special_tokens=False) for c in z], m.device
            )
            v = m(**x, use_cache=False, logits_to_keep=1).logits[:, 0]
            obs["original"].append(measure(v, 151657).cpu())
            if j % 64 == 0:
                print(panel, j, len(a), round(perf_counter() - start, 1), flush=True)
    finally:
        for handle in handles:
            handle.remove()
    undo = torch.tensor(order).argsort()
    output = {k: torch.cat(v)[undo] for k, v in obs.items()}
    assert all(len(v) == len(a) for v in output.values())
    output["ids"] = [c.uid for c in a]
    torch.save(output, file)


def evaluate(r, panel, view):
    a = prompts(panel)
    assert [c.uid for c in a] == r["ids"]
    ix = defaultdict(list)
    for i, c in enumerate(a):
        ix["all"].append(i)
        ix[c.group.removesuffix("_act").removesuffix("_skip")].append(i)
    want = torch.tensor([bool(c.calls) for c in a])
    p = torch.tensor(
        [
            (
                -1
                if c.group.startswith("shift_") and c.group.split("_")[1] in INVERSE
                else 1
            )
            for c in a
        ]
    )
    e = (2 * want.long() - 1) * p
    result = {}
    for label, method in view.items():
        i, reads = method
        x = r[str(i) + "_ln2"].float()
        g, u, n = reads
        equal = x @ u
        pol = x @ (g[0] - g[1]) / 12
        off = -x @ (g[0] + g[1]) / 12
        power = response(x, g, u, n)
        original = r["original"][:, 1] == 151657
        table = {}
        for name, j in ix.items():
            row = dict(
                n=len(j),
                start=int((original[j] == want[j]).sum()),
                n_active=int((power[j].abs() > 0.25).sum()),
                n_large=int((power[j].abs() > 0.75).sum()),
                rms=float(power[j].square().mean().sqrt()),
                mean=float(power[j].mean()),
                max_abs=float(power[j].abs().max()),
                Pmean=float(pol[j].mean()),
                inhibitor=float(off[j].mean()),
            )
            if panel.startswith("shift"):
                row.update(
                    E=int((equal[j] * e[j] > 0).sum()),
                    P=int((p[j] * pol[j] > 0).sum()),
                    two=int((e[j] * p[j] * equal[j] * pol[j] > 0).sum()),
                    signal=int((e[j] * p[j] * power[j] > 0).sum()),
                    strong_correct=int((e[j] * p[j] * power[j] > 0.25).sum()),
                    strong_incorrect=int((e[j] * p[j] * power[j] < -0.25).sum()),
                )
            table[name] = row
        result[label] = table
    return result


def source():
    for i in (17, 19, 21, 27):
        for rank, style in ((512, "both"), (512, "paired"), (1024, "both")):
            for mode in ("open", "guard"):
                yield f"i{i}_b{rank}_{style}_{mode}", (i, read(i, rank, style, mode))


def report(panel, views):
    buf = torch.load(WORK / ("drift-" + panel + ".pt"), weights_only=True)
    return evaluate(buf, panel, views)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    a = ap.parse_args()
    m = model_at()
    plots = None
    for panel in a.panels:
        record(m, panel)
        if plots is None:
            plots = dict(source())
        rep = report(panel, plots)
        print(panel, rep["i17_b512_both_guard"]["all"], flush=True)
        save(OUT / ("drift-" + panel + ".json"), rep)
