"""Preserve the forward-only development interventions, including failures.

The release patches are self-contained. This separate catalog is for
reproducing development experiments on independent prompts. It cannot
authorize an additional BFCL evaluation.
"""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from .checkpoint import EVIDENCE, WORK, patch_files, write_json, read_patch
from .evaluate import LOCK, ROOT, hash_file

CATALOG = ROOT / "wsp/exploration"
BANKS = (
    "factors",
    "spare",
    "conditions",
    "mechanisms",
    "bank",
    "expansion",
    "joint",
    "guard",
    "dependency",
    "transfer",
    "wait",
    "neurons",
    "logic",
    "conditions-after",
    "symmetry",
    "product",
    "disjoint",
)


def entries():
    rows = {}
    for f in sorted(EVIDENCE.glob("screen-*.json")):
        panel = f.stem.removeprefix("screen-")
        for name, v in json.loads(f.read_text()).items():
            rows[panel + "/" + name] = v["specs"]
    for f in sorted(EVIDENCE.glob("plan-*.json")):
        panel = f.stem.removeprefix("plan-")
        for name, ops in json.loads(f.read_text()).items():
            if not ops:
                continue
            label = panel + "/" + name
            if label in rows and rows[label] != ops:
                raise ValueError(label)
            rows[label] = ops
    rows["trial/dense"] = [dict(layer=16, name="mismatch.16", op="mlp", scale=0.5)]
    return rows


def gather(rows):
    keys = {o["name"] for ops in rows.values() for o in ops if "name" in o}
    bank = {}
    for label in BANKS:
        data = torch.load(WORK / f"{label}.pt", map_location="cpu", weights_only=True)
        for k in data.keys() & keys:
            a, b = data[k]
            if k in bank and not (torch.equal(a, bank[k][0]) and torch.equal(b, bank[k][1])):
                raise ValueError(f"Ambiguous factor {k}")
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            assert a.ndim == b.ndim == 1 and a.numel() == 2048
            bank[k] = a, b
    if keys - bank.keys():
        raise ValueError(keys - bank.keys())
    return bank


def build():
    if LOCK.exists() or CATALOG.exists():
        raise FileExistsError("Already packaged")
    rows = entries()
    bank = gather(rows)
    ops, trial = read_patch(WORK / "trial-patch")
    assert rows["trial/dense"] == ops
    assert all(torch.equal(x, y) for k in trial for x, y in zip(trial[k], bank[k]))
    arrays = {}
    for name, (a, b) in bank.items():
        arrays[name + ".write"] = a.float().contiguous().clone()
        arrays[name + ".read"] = b.float().contiguous().clone()
    CATALOG.mkdir()
    path = CATALOG / "factors.safetensors"
    save_file(arrays, path)
    write_json(
        CATALOG / "index.json",
        dict(
            recipes=rows,
            sha256=hash_file(path),
            n_unique=len(set(json.dumps(ops, sort_keys=True) for ops in rows.values())),
            n_factors=len(bank),
        ),
    )
    restored, check = read()
    assert rows == restored
    assert all(torch.equal(x, y) for k in bank for x, y in zip(bank[k], check[k]))


def read():
    meta = json.loads((CATALOG / "index.json").read_text())
    source = CATALOG / "factors.safetensors"
    if hash_file(source) != meta["sha256"]:
        raise ValueError("Corrupt research catalog")
    raw = load_file(source)
    bank = {k[:-6]: (raw[k], raw[k[:-6] + ".read"]) for k in raw if k.endswith(".write")}
    if len(bank) != meta["n_factors"]:
        raise ValueError("Factor count")
    print(
        len(meta["recipes"]),
        "labels,",
        meta["n_unique"],
        "unique nonempty recipes,",
        len(bank),
        "pairs",
    )
    return meta["recipes"], bank


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--build", action="store_true")
    group.add_argument("--export", nargs=2, metavar=("RECIPE", "DIRECTORY"))
    group.add_argument("--list", action="store_true")
    args = parser.parse_args()
    if args.build:
        build()
    else:
        recipes, factors = read()
        if args.export:
            name, directory = args.export
            patch_files(Path(directory), recipes[name], factors)
        if args.list:
            print("\n".join(sorted(recipes)))
