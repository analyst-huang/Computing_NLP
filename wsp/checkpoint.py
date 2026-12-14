"""Build and independently audit a standalone HF checkpoint in a fresh folder.

All original files are copied first. Only the byte ranges belonging to selected
safetensors may then be modified. A patch consists of JSON and FP32 factors.
Rebuilding and verifying a release requires no GPU and no evaluation data.
"""

import argparse
import hashlib
import json
import math
from pathlib import Path
import shutil
import tempfile

import torch
from .evaluate import BASE, ROOT, hash_file
from .edits import change, key
from safetensors import safe_open
from safetensors.torch import load_file, save_file

EVIDENCE = ROOT / "wsp/evidence"
WORK = ROOT / "wsp/work"
ORIGIN = "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
INDEX = "model.safetensors.index.json"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


def inventory(folder):
    return {p.name: hash_file(p) for p in sorted(folder.iterdir()) if p.is_file()}


def origin():
    files = {}
    for line in (EVIDENCE / "original.sha256").read_text().splitlines():
        sha, file = line.split(maxsplit=1)
        if file.startswith("models/Qwen3-1.7B/"):
            files[Path(file).name] = sha
    if not files or INDEX not in files:
        raise RuntimeError("Source verification hashes not found")
    return files


def check_origin(base):
    expected = origin()
    for name, sha in expected.items():
        if hash_file(base / name) != sha:
            raise ValueError(f"Source file mismatch: {name}")
    return expected


def digest(tensor):
    return hashlib.sha256(tensor.contiguous().view(torch.uint8).numpy()).hexdigest()


def patch_files(folder, specs, factors):
    folder.mkdir(parents=True, exist_ok=False)
    arrays = {}
    for s in specs:
        if "name" in s:
            name = s["name"]
            a, b = factors[name]
            arrays[name + ".write"] = a.contiguous().float().cpu()
            arrays[name + ".read"] = b.contiguous().float().cpu()
    if arrays:
        save_file(arrays, folder / "factors.safetensors")
    recipe = dict(
        base_model="Qwen/Qwen3-1.7B",
        revision=ORIGIN,
        source_sha256=origin(),
        operations=specs,
        factors_sha256=hash_file(folder / "factors.safetensors") if arrays else None,
    )
    write_json(folder / "recipe.json", recipe)


def read_patch(folder):
    recipe = json.loads((folder / "recipe.json").read_text())
    if recipe["source_sha256"] != origin() or recipe["revision"] != ORIGIN:
        raise ValueError("Patch was created for a different checkpoint")
    factors = {}
    if recipe["factors_sha256"]:
        path = folder / "factors.safetensors"
        if hash_file(path) != recipe["factors_sha256"]:
            raise ValueError("Corrupt patch")
        arrays = load_file(path)
        for spec in recipe["operations"]:
            if "name" in spec:
                n = spec["name"]
                factors[n] = arrays[n + ".write"], arrays[n + ".read"]
    if not recipe["operations"]:
        raise ValueError("Empty recipe")
    return recipe["operations"], factors


def expected_tensor(tensor, name, specs, factors):
    for s in specs:
        if key(s) == name:
            tensor = change(tensor, s, factors)
    return tensor


def header(path):
    with path.open("rb") as src:
        nbytes = int.from_bytes(src.read(8), "little")
        return 8 + nbytes, json.loads(src.read(nbytes))


def same_manifest(reference, measured):
    """Require exact bytes. Allow CPU reduction-order variation in two norms."""
    from copy import deepcopy

    normalized = deepcopy(measured)
    for name, fields in normalized["changes"].items():
        if name not in reference["changes"]:
            return False
        for stat in ("frobenius", "relative_frobenius"):
            target = reference["changes"][name][stat]
            if not math.isclose(fields[stat], target, rel_tol=2e-5):
                return False
            fields[stat] = target
    return reference == normalized


@torch.inference_mode()
def audit(base, dest, patch):
    original = check_origin(base)
    specs, factors = read_patch(patch)
    touched = {key(s) for s in specs}
    checked, numel, changes = 0, 0, {}
    index = json.loads((base / INDEX).read_text())["weight_map"]
    files = inventory(dest)
    if set(files) != set(original):
        raise ValueError("Unexpected checkpoint files")
    for filename in files:
        p, q = base / filename, dest / filename
        if p.samefile(q) or q.is_symlink():
            raise ValueError(f"Unexpected link to original: {q}")
        if not filename.endswith(".safetensors"):
            if files[filename] != original[filename]:
                raise ValueError(f"Changed ancillary file: {filename}")
            continue
        if header(p) != header(q):
            raise ValueError(f"Changed safetensors header: {filename}")
        with safe_open(p, framework="pt") as source, safe_open(q, framework="pt") as target:
            for name in source.keys():
                if index[name] != filename:
                    raise ValueError(name)
                a, b = source.get_tensor(name), target.get_tensor(name)
                ref = expected_tensor(a, name, specs, factors)
                if not torch.equal(ref.view(torch.uint8), b.view(torch.uint8)):
                    raise ValueError(f"Byte mismatch: {name}")
                checked += 1
                numel += a.numel()
                if name in touched:
                    diff = b.float() - a.float()
                    count = int((a.view(torch.int16) != b.view(torch.int16)).sum())
                    if not count:
                        raise RuntimeError(f"Empty edit: {name}")
                    changes[name] = dict(
                        shape=list(a.shape),
                        dtype=str(a.dtype),
                        storage_entries=a.numel(),
                        changed=count,
                        before_sha256=digest(a),
                        after_sha256=digest(b),
                        max_abs=float(diff.abs().max()),
                        frobenius=float(diff.norm()),
                        relative_frobenius=float(diff.norm() / a.float().norm()),
                    )
    if touched != changes.keys() or checked != len(index):
        raise RuntimeError("Requested tensor missing")
    report = dict(
        verified_tensors=checked,
        storage_entries=numel,
        changed_entries=sum(item["changed"] for item in changes.values()),
        distinct_parameters=numel - 151936 * 2048,
        changes=changes,
        checkpoint_sha256=files,
        recipe_sha256=hash_file(patch / "recipe.json"),
    )
    previous = patch / "manifest.json"
    if previous.is_file() and not same_manifest(json.loads(previous.read_text()), report):
        raise RuntimeError("Mismatch between reconstructed checkpoint and release manifest")
    return report


@torch.inference_mode()
def rebuild(base, dest, patch):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Use an unused destination: {dest}")
    files = check_origin(base)
    specs, factors = read_patch(patch)
    target_keys = {key(s) for s in specs}
    index = json.loads((base / INDEX).read_text())["weight_map"]
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".wsp-build-") as stage:
        staged = Path(stage) / "checkpoint"
        staged.mkdir()
        for name in files:
            shutil.copyfile(base / name, staged / name)
        for name in sorted(target_keys):
            shard = index[name]
            with safe_open(base / shard, framework="pt") as f:
                x = expected_tensor(f.get_tensor(name), name, specs, factors)
            offset, table = header(staged / shard)
            start, end = table[name]["data_offsets"]
            raw = x.contiguous().view(torch.uint8).numpy().tobytes()
            if table[name]["dtype"] != "BF16" or end - start != len(raw):
                raise RuntimeError(f"Invalid storage layout: {name}")
            with (staged / shard).open("r+b") as out:
                out.seek(offset + start)
                out.write(raw)
        report = audit(base, staged, patch)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        staged.rename(dest)
    return report


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["export", "rebuild", "verify"])
    ap.add_argument("patch", type=Path)
    ap.add_argument("destination", type=Path)
    ap.add_argument("--base", type=Path, default=BASE)
    ap.add_argument("--plans", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--factors", type=Path, default=WORK / "factors.pt")
    args = ap.parse_args()
    torch.set_num_threads(4)
    if args.mode == "export":
        if not args.plans or not args.name:
            ap.error("export requires --plans and --name")
        specs = json.loads(args.plans.read_text())[args.name]
        factors = (
            torch.load(args.factors, map_location="cpu", weights_only=True)
            if any("name" in spec for spec in specs)
            else {}
        )
        patch_files(args.patch, specs, factors)
    run = audit if args.mode == "verify" else rebuild
    report = run(args.base.resolve(), args.destination, args.patch)
    if args.mode == "export":
        write_json(args.patch / "manifest.json", report)
    print(
        args.mode,
        report["verified_tensors"],
        "tensors verified.",
        report["changed_entries"],
        "BF16 values changed.",
        list(report["changes"]),
    )


if __name__ == "__main__":
    main()
