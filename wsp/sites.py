"""Localize effects of the physical patch by reusing prefix KV states.

This forward-only experiment never generates text. Every pass uses either
an unchanged checkpoint or a verified patched checkpoint. Each prefix is
run twice. Its cache is read once by each model on the same final input ID.
No benchmark problems or benchmark results enter the experiment.
"""

import argparse
from collections import defaultdict
from dataclasses import replace
import json
from pathlib import Path

from safetensors import safe_open
from .anchors import batches, panel_frames
from .checkpoint import INDEX, read_patch
from .edits import key
from .probe import BASE, WORK, EVIDENCE, CALL_ID, load_model, torch


def decisions(split, tok):
    # Keep exactly one event at the end of each prefix. Directly observe
    # its logits. Do not feed the held-out next token to either pass.
    points = []
    roles = {"abstain", "start", "close", "comma", "empty", "nonempty", "stop", "more", "endname"}
    for f in panel_frames(split, tok):
        for pos, role in f.events:
            if role not in roles:
                continue
            target = f.ids[pos] if pos < len(f.ids) else -1
            point = replace(f, ids=f.ids[:pos], events=[(pos, role)], regions=f.regions[:pos])
            point.expected = target
            points.append(point)
    return points


def states(model, patch):
    """Fast model switch by copying only the touched parameters."""
    specs, _ = read_patch(patch)
    source = json.loads((BASE / INDEX).read_text())["weight_map"]
    entries = []
    for name in sorted(set(map(key, specs))):
        with safe_open(BASE / source[name], framework="pt") as archive:
            a = archive.get_tensor(name).to(model.device)
        param = model.get_parameter(name)
        b = param.detach().clone()
        assert a.dtype == b.dtype and not torch.equal(a, b)
        entries.append((param, (a, b)))

    active = 1

    def switch(variant):
        nonlocal active
        if active != variant:
            for p, choices in entries:
                p.copy_(choices[variant])
            active = variant

    return switch


@torch.inference_mode()
def factorial(points, tok, model, switch):
    ordered = sorted(points, key=lambda f: len(f.ids))
    cursor = 0
    observations = []
    for step, (x, events, _) in enumerate(batches(points, tok.pad_token_id)):
        group = ordered[cursor : cursor + len(events)]
        cursor += len(events)
        assert [(f.uid, f.events[0][1]) for f in group] == [(e[3], e[5]) for e in events]
        assert len(group) == len(x.input_ids)
        width = x.input_ids.size(1) - 1
        assert width > 0
        goal = torch.tensor([f.expected for f in group], device=model.device)
        wanted = torch.where(goal < 0, CALL_ID, goal)
        ix = torch.arange(len(group), device=model.device)
        results = []
        for past in (0, 1):
            switch(past)
            cache = model.model(
                **{k: z[:, :-1] for k, z in x.items()}, use_cache=True
            ).past_key_values
            assert cache.get_seq_length() == width
            for final in (0, 1):
                switch(final)
                out = model(
                    input_ids=x.input_ids[:, -1:],
                    attention_mask=x.attention_mask,
                    position_ids=x.position_ids[:, -1:],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
                logits = out.logits[:, 0].float()
                hit = logits.argmax(-1) == wanted
                margins = logits[ix, wanted]
                logits[ix, wanted] = -torch.inf
                margins = margins - logits.amax(-1)
                results.append(
                    torch.stack(
                        [
                            torch.where(goal < 0, -margins, margins),
                            torch.where(goal < 0, ~hit, hit).float(),
                        ],
                        -1,
                    )
                )
                cache.crop(width)
                assert cache.get_seq_length() == width
                del out, logits
            del cache
        values = torch.stack(results, 1).cpu().tolist()
        for point, four in zip(group, values):
            observations.append(
                dict(
                    uid=point.uid,
                    group=point.group,
                    role=point.events[0][1],
                    margins=[r[0] for r in four],
                    hits=[int(r[1]) for r in four],
                )
            )
        if step % 40 == 0:
            print(cursor, len(points), flush=True)
    assert cursor == len(points)
    switch(1)
    return observations


def summary(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["role"]].append(row)
    report = {}
    for role, group in groups.items():
        margins = torch.tensor([r["margins"] for r in group])
        h = torch.tensor([r["hits"] for r in group], dtype=torch.int)
        baseline, final, prefix, both = margins.unbind(1)
        full_change = both - baseline
        changed = h[:, 0] != h[:, 3]
        stats = {
            "n": len(group),
            "correct": h.sum(0).tolist(),
            "mean_margin": margins.mean(0).tolist(),
            "final_only_effect": float((final - baseline).mean()),
            "prefix_only_effect": float((prefix - baseline).mean()),
            "interaction": float((both - prefix - final + baseline).mean()),
            "combined_effect": float(full_change.mean()),
            "mean_abs_combined_change": float(full_change.abs().mean()),
            "mean_abs_residual_final_only": float((both - final).abs().mean()),
            "mean_abs_residual_prefix_only": float((both - prefix).abs().mean()),
            "changed": int(changed.sum()),
            "reproduced_by_final_only": int((changed & h[:, 1].eq(h[:, 3])).sum()),
            "reproduced_by_prefix_only": int((changed & h[:, 2].eq(h[:, 3])).sum()),
        }
        report[role] = stats
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("patch", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("splits", nargs="+")
    ap.add_argument("--limit", type=int)
    args = ap.parse_args()
    model, tok = load_model(args.checkpoint)
    switch = states(model, args.patch)
    result = {"order": ["base", "last_only", "prefix_only", "both"], "panels": {}, "by_group": {}}
    for split in args.splits:
        items = decisions(split, tok)[: args.limit]
        rows = factorial(items, tok, model, switch)
        report = summary(rows)
        for k, r in report.items():
            print(
                split,
                k,
                r["n"],
                r["correct"],
                *(
                    round(r[q], 3)
                    for q in (
                        "final_only_effect",
                        "prefix_only_effect",
                        "interaction",
                        "combined_effect",
                    )
                ),
            )
        if args.limit is None:
            result["panels"][split] = report
            grouped = defaultdict(list)
            for row in rows:
                grouped[row["group"]].append(row)
            result["by_group"][split] = {k: summary(z) for k, z in sorted(grouped.items())}
            (WORK / f"sites-{args.name}-{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows)
            )
            (EVIDENCE / f"sites-{args.name}.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
