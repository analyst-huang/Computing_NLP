"""Create reproducible, local archives from an already frozen experiment."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

from .evaluate import LOCK, ROOT, hash_file

HOME = ROOT / "wsp"
OUT = HOME / "dist"

NOTE = """# Qwen3-1.7B WSP

This is the frozen primary weight edit. The original weights are required
separately. Use the two original BF16 safetensors shards and seven auxiliary
files for Qwen/Qwen3-1.7B revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e.
The operation list and SHA-256 checksums are in wsp/release/primary/recipe.json.
This package contains no prompt data, benchmark answers or original model.

Use Python 3.10 with PyTorch, NumPy and safetensors. From this extracted
directory, replace /path/to/original with the local original model folder.
Use a new destination.

    python -m wsp.checkpoint rebuild wsp/release/primary ./Qwen3-1.7B-WSP --base /path/to/original
    python -m wsp.checkpoint verify wsp/release/primary ./Qwen3-1.7B-WSP --base /path/to/original

Rebuilding copies the source files without linking to them, applies the
specified FP32 operations and rounds to BF16 after each operation. It
verifies all tensors and refuses to overwrite a destination. A successful
rebuild is an ordinary Hugging Face checkpoint. To revert, point the loader
back to the original model. No adapter or inference hook is needed.

The SHA256SUMS file covers the uncompressed contents of this package.
"""


def fileset(name):
    if name == "patch":
        files = [
            HOME / f
            for f in (
                "__init__.py",
                "evaluate.py",
                "checkpoint.py",
                "edits.py",
                "evidence/original.sha256",
            )
        ]
        files += sorted((HOME / "release/primary").glob("*"))
    else:
        files = [*HOME.glob("*.py"), *HOME.glob("*.md"), HOME / ".gitignore"]
        for key in ("evidence", "exploration", "release", "figures"):
            files += sorted((HOME / key).rglob("*"))
    return {
        str(p.relative_to(ROOT)): p.read_bytes()
        for p in files
        if p.is_file() and "__pycache__" not in p.parts
    }


def digest(b):
    return hashlib.sha256(b).hexdigest()


def pack(name):
    data = fileset(name)
    if name == "patch":
        data["README.md"] = NOTE.encode()
    else:
        if "wsp/README.md" not in data or "wsp/evidence/bfcl-full-base-vs-edited.json" not in data:
            raise FileNotFoundError("Full study is not ready to package")
    sums = {k: digest(v) for k, v in data.items()}
    data["SHA256SUMS"] = "".join(f"{sums[k]}  {k}\n" for k in sorted(sums)).encode()
    OUT.mkdir(exist_ok=True)
    arch = OUT / f"Qwen3-1.7B-WSP-{name}.zip"
    with NamedTemporaryFile(dir=OUT, delete=False) as pending:
        with zipfile.ZipFile(pending, "w") as z:
            for rel, v in sorted(data.items()):
                info = zipfile.ZipInfo(rel)
                info.external_attr = 0o100644 << 16
                z.writestr(info, v, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        temp = Path(pending.name)
    with zipfile.ZipFile(temp) as z:
        if (
            z.testzip() is not None
            or set(z.namelist()) != set(data)
            or any(z.read(k) != v for k, v in data.items())
        ):
            raise RuntimeError("Archive verification failure")
    if arch.exists() and hash_file(arch) != hash_file(temp):
        temp.unlink()
        raise FileExistsError(f"Refuse to change a previous delivery: {arch}")
    temp.chmod(0o644)
    temp.replace(arch)
    checksum = hash_file(arch)
    arch.with_suffix(".zip.sha256").write_text(f"{checksum}  {arch.name}\n")
    print(arch.name, arch.stat().st_size, "bytes", len(data), "files", checksum)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("name", choices=("patch", "study"))
    args = parser.parse_args()
    manifest = json.loads(LOCK.read_text())
    for category in ("evidence", "sources"):
        for rel, sha in manifest[category].items():
            if hash_file(ROOT / rel) != sha:
                raise RuntimeError(f"Sealed input changed: {rel}")
    pack(args.name)
