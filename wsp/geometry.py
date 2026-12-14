"""Audit actual support, BF16 perturbation and directional specificity."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from safetensors import safe_open

from .checkpoint import INDEX, expected_tensor, read_patch
from .edits import key
from .probe import BASE, EVIDENCE, torch


def tensor(folder, shard, name):
    with safe_open(folder / shard, framework="pt") as f:
        return f.get_tensor(name).clone()


def matrix_stats(base, actual, operations, bank):
    by_row = operations[0].get("matrix") in ("gate", "up")
    if by_row:
        base, actual = base.T.contiguous(), actual.T.contiguous()
    active = (base.view(torch.int16) != actual.view(torch.int16)).any(0)
    support = torch.zeros_like(active)
    terms, ideal = {}, torch.zeros_like(base, dtype=torch.float32)
    for op in operations:
        a, b = bank[op["name"]]
        if op["op"] == "replace":
            i = op["column"]
            value = a * op["scale"] - base[:, i].float()
            support[i] = True
            ideal[:, i] = value
            terms[op["name"]] = dict(
                multiplier=op["scale"],
                kind="replace",
                original_units_frobenius=float(value.norm()),
                columns=1,
                support=[i],
            )
            continue
        support |= b.ne(0)
        ideal.add_(torch.outer(a, b), alpha=op["scale"])
        terms[op["name"]] = dict(
            multiplier=op["scale"],
            original_units_frobenius=float(b.norm() * a.norm() * abs(op["scale"])),
            columns=int(b.count_nonzero()),
            support=b.nonzero().flatten().tolist(),
            largest_read_columns=b.abs().topk(8).indices.tolist(),
            write_norm=float(a.norm()),
            read_norm=float(b.norm()),
        )
    assert not (active & ~support).any()
    residual = actual.float() - base.float()
    change = residual[:, support].double().contiguous()
    target = ideal[:, support].double().contiguous()
    # These tall matrices have only a few hundred active input coordinates.
    values = torch.linalg.svdvals(change)
    dim = len(operations)
    kept = float(values[:dim].square().sum() / values.square().sum())
    return dict(
        terms=terms,
        axis="rows" if by_row else "columns",
        touched_slices=int(active.sum()),
        union_columns=int(support.sum()),
        supports_overlap=sum(t["columns"] for t in terms.values()) - int(support.sum()),
        actual_frobenius=float(change.norm()),
        ideal_frobenius=float(target.norm()),
        relative_rounding_error=float((change - target).norm() / target.norm()),
        rounding_alignment=float(
            torch.cosine_similarity(target.flatten(), change.flatten(), dim=0)
        ),
        leading_singular_values=values[:6].tolist(),
        ideal_rank_bound=dim,
        energy_fraction_within_rank_bound=kept,
        max_delta=float(change.abs().max()),
        changed_scalars=int((actual.view(torch.int16) != base.view(torch.int16)).sum()),
    )


@torch.inference_mode()
def audit(name, patch, destination, cuda=False):
    index = json.loads((BASE / INDEX).read_text())["weight_map"]
    specs, bank = read_patch(patch)
    layers = defaultdict(list)
    for spec in specs:
        if spec["op"] not in ("mlp", "replace"):
            raise ValueError(spec)
        layers[key(spec)].append(spec)
    report = {}
    for w, operations in sorted(layers.items()):
        x = tensor(BASE, index[w], w)
        y = tensor(destination, index[w], w)
        check = expected_tensor(x, w, specs, bank)
        assert torch.equal(check.view(torch.int16), y.view(torch.int16))
        stats = matrix_stats(x, y, operations, bank)
        if cuda:
            device_result = expected_tensor(x.cuda(), w, specs, bank).cpu()
            stats["cuda_bit_differences"] = int(
                (device_result.view(torch.int16) != y.view(torch.int16)).sum()
            )
            if stats["cuda_bit_differences"]:
                raise ValueError("Different BF16 edits on GPU and CPU")
        report[w] = stats
        print(
            w,
            stats["changed_scalars"],
            stats["touched_slices"],
            stats["energy_fraction_within_rank_bound"],
        )
    (EVIDENCE / f"geometry-{name}.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("patch", type=Path)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--cuda", action="store_true")
    args = ap.parse_args()
    torch.set_num_threads(4)
    audit(args.name, args.patch, args.checkpoint, args.cuda)
