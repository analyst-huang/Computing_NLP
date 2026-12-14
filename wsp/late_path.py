"""Supplementary activation experiment on independent development inputs.

The clamp holds a sublayer's output fixed at the value it would have had
without the edit. It is confined to the last position of a diagnostic pass.
There is no generation, candidate selection, training or use of BFCL data.
"""

from argparse import ArgumentParser
from collections import defaultdict
import json

import numpy as np

from .anchors import batches
from .evaluate import LOCK, hash_file
from .probe import BASE, ROOT, EVIDENCE, WORK, CALL_ID, torch, load_model
from .sites import decisions, states

TASKS = {
    "xdev": {"start", "abstain"},
    "syntax_empty_dev": {"empty", "nonempty"},
    "bundle_dev": {"comma", "close"},
    "wait_dev": {"stop", "more"},
}
ENDS = (21, 27)
MODES = ("attention", "mlp", "both")
NAMES = ("base", "edited") + tuple(f"{m}_from_{j}" for j in ENDS for m in MODES)


def choose(split, tok):
    points = [f for f in decisions(split, tok) if f.events[0][1] in TASKS[split]]
    return sorted(points, key=lambda f: len(f.ids))


def register(model, current, memory):
    handles = []

    def make(key):
        layer, kind = key

        def instrument(module, args, output):
            # These are unnormalized additive updates, before residual addition.
            assert output.size(1) == 1
            if current["save"]:
                memory[key] = output.detach().clone()
            elif layer >= current["lower"] and current["which"] in (kind, "both"):
                return memory[key]

        return instrument

    assert len(model.model.layers) == 28
    for layer in range(min(ENDS), 28):
        block = model.model.layers[layer]
        for kind, mod in (("attention", block.self_attn.o_proj), ("mlp", block.mlp.down_proj)):
            handles.append(mod.register_forward_hook(make((layer, kind))))
    return handles


@torch.inference_mode()
def measure(model, switch, x, group):
    width = x.input_ids.size(1) - 1
    assert width > 0
    last = {k: v[:, -1:] for k, v in x.items() if k != "attention_mask"}
    switch(0)
    cache = model.model(**{k: v[:, :-1] for k, v in x.items()}, use_cache=True).past_key_values
    assert cache.get_seq_length() == width

    def forward():
        out = model(
            **last,
            attention_mask=x.attention_mask,
            use_cache=True,
            past_key_values=cache,
            logits_to_keep=1,
        )
        z = out.logits[:, 0].float()
        cache.crop(width)
        assert cache.get_seq_length() == width
        return z

    goal = torch.tensor([f.expected for f in group], device=model.device)
    positive = goal >= 0
    expected = torch.where(positive, goal, CALL_ID)
    base = forward()
    state = dict(save=True, which=None, lower=28)
    data = {}
    handles = register(model, state, data)
    scores = []

    def save(z):
        hit = z.argmax(-1).eq(expected)
        sought = z.gather(-1, expected[:, None]).squeeze(-1)
        z.scatter_(-1, expected[:, None], -torch.inf)
        m = sought - z.amax(-1)
        scores.append(torch.stack([torch.where(positive, m, -m), hit.eq(positive).float()], -1))

    try:
        baseline = forward()
        assert torch.equal(baseline, base) and len(data) == 14
        save(baseline)
        state["save"] = False
        switch(1)
        edited = forward()
        save(edited.clone())
        for lower in ENDS:
            state["lower"] = lower
            for kind in MODES:
                state["which"] = kind
                save(forward())
    finally:
        for handle in handles:
            handle.remove()
    assert torch.equal(edited, forward()), "Hook removal or cache reset failed"
    values = torch.stack(scores, 1).cpu().tolist()
    for f, trial in zip(group, values, strict=True):
        yield dict(
            uid=f.uid,
            group=f.group,
            role=f.events[0][1],
            margins=[v[0] for v in trial],
            correct=[int(v[1]) for v in trial],
        )


def summary(items):
    matrix = np.array([r["margins"] for r in items])
    x = matrix.mean(0)
    diff = matrix - matrix[:, :1]
    r = dict(
        n=len(items),
        correct=np.array([r["correct"] for r in items]).sum(0).tolist(),
        mean_margin=x.tolist(),
        mean_shift=diff.mean(0).tolist(),
        mean_abs_shift=np.abs(diff).mean(0).tolist(),
        clamps={},
    )
    for lower in ENDS:
        a, m, both = [x[NAMES.index(f"{k}_from_{lower}")] for k in MODES]
        full = x[1]
        r["clamps"][lower] = {
            "attention_removed": full - a,
            "mlp_removed": full - m,
            "both_removed": full - both,
            "interaction": full - a - m + both,
        }
    return r


def summarize(items, split):
    grouped = defaultdict(list)
    for r in items:
        role = r["role"]
        grouped[role].append(r)
        if split == "xdev":
            suffix = "right" if r["correct"][0] else "wrong"
            grouped[role + "_originally_" + suffix].append(r)
        else:
            grouped[r["group"] + "." + role].append(r)
    return {key: summary(grouped[key]) for key in sorted(grouped)}


def main():
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    smoke = ap.parse_args().smoke
    patch = ROOT / "wsp/release/primary"
    edited = BASE.with_name("Qwen3-1.7B-WSP")
    manifest = json.loads(LOCK.read_text())
    for name, path in (("base", BASE), ("edited", edited)):
        assert {p.name: hash_file(p) for p in path.glob("*.safetensors")} == manifest["models"][
            name
        ]["sha256"]
    model, tok = load_model(edited)
    switch = states(model, patch)
    result = dict(
        order=NAMES,
        mode="last input position only, original KV prefix, positive margin favors correct decision",
        checks="unmodified and edited logits reproduced bitwise in every batch",
        source_sha256=hash_file(ROOT / "wsp/late_path.py"),
        panels={},
    )
    for split in TASKS:
        points = choose(split, tok)
        if smoke:
            points = points[:5]
        all_rows = []
        for j, (x, events, _) in enumerate(batches(points, tok.pad_token_id)):
            group = points[len(all_rows) : len(all_rows) + len(events)]
            assert [(f.uid, f.events[0][1]) for f in group] == [(e[3], e[5]) for e in events]
            all_rows.extend(measure(model, switch, x, group))
            if j % 20 == 0:
                print(split, len(all_rows), len(points), flush=True)
        assert len(all_rows) == len(points)
        result["panels"][split] = summarize(all_rows, split)
        if not smoke:
            (WORK / f"clamp-{split}.jsonl").write_text(
                "".join(json.dumps(r) + "\n" for r in all_rows)
            )
        for role in sorted(TASKS[split]):
            if role not in result["panels"][split]:
                continue
            s = result["panels"][split][role]
            print(split, role, s["correct"], np.round(s["mean_shift"], 2).tolist())
    if not smoke:
        (EVIDENCE / "late-path.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
