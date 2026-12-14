"""Independent NumPy replay of the selected BF16 weight arithmetic.

Use integer bit patterns and round-to-nearest-ties-to-even. This check
does not use the routine that performed the surgery. It reads only the
affected arrays. The separate checkpoint audit checks every other byte.
"""

import argparse
import json
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from .checkpoint import BASE, EVIDENCE, INDEX, read_patch


def as_f32(bits):
    return (bits.astype(np.uint32) << 16).view(np.float32)


def as_bf16(v):
    x = np.asarray(v, dtype=np.float32)
    assert np.isfinite(x).all()
    bits = x.view(np.uint32)
    low = (bits >> 16) & 1
    rounded = (bits + (0x7FFF + low)) >> 16
    return rounded.astype(np.uint16)


def raw(folder, index, key):
    with safe_open(folder / index[key], framework="pt") as f:
        return f.get_tensor(key).view(torch.uint16).numpy().copy()


def matrix(op):
    part = op.get("matrix", "down")
    return f"model.layers.{op['layer']}.mlp.{part}_proj.weight"


def manual(before, operations, bank):
    bits = before.copy()
    for op in operations:
        a, b = [v.numpy() for v in bank[op["name"]]]
        if op["op"] == "mlp":
            cols = np.flatnonzero(b)
            # FP32 outer product, followed by a scaled add. A double
            # accumulator models a fused scaled add rounded once to FP32.
            outer = np.multiply.outer(a, b[cols])
            front = as_f32(bits[:, cols])
            assert outer.dtype == np.float32
            bits[:, cols] = as_bf16(
                front.astype(np.float64) + outer.astype(np.float64) * op["scale"]
            )
        elif op["op"] == "replace":
            pos = op["column"]
            vector = as_bf16(a * np.float32(op["scale"]))
            if op["matrix"] == "down":
                bits[:, pos] = vector
            else:
                bits[pos, :] = vector
        else:
            raise ValueError(op)
    return bits


def verify(patch, dest):
    index = json.loads((BASE / INDEX).read_text())["weight_map"]
    operations, bank = read_patch(patch)
    totals = {}
    for key in sorted(set(map(matrix, operations))):
        ops = [op for op in operations if matrix(op) == key]
        before = raw(BASE, index, key)
        actual = raw(dest, index, key)
        expected = manual(before, ops, bank)
        totals[key] = dict(
            checked=int(actual.size),
            changed=int((actual != before).sum()),
            mismatches=int((expected != actual).sum()),
        )
        print(key, totals[key])
    if any(v["mismatches"] for v in totals.values()):
        raise ValueError(f"Numerical disagreement: {patch}")
    return totals


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("patch", type=Path, nargs="?")
    ap.add_argument("destination", type=Path, nargs="?")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        from .freeze import SELECTION, destination, patch_dir

        models = json.loads(SELECTION.read_text())["models"]
        report = {tag: verify(patch_dir(tag), destination(tag)) for tag in models}
        (EVIDENCE / "bitcheck.json").write_text(json.dumps(report, indent=2) + "\n")
    elif args.patch and args.destination:
        verify(args.patch, args.destination)
    else:
        ap.error("provide both paths or --all")
