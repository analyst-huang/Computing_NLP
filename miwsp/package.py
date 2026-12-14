"""Verified offline bundles. No prompts, answers or predictions from BFCL."""

from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
import hashlib, json, subprocess, sys, zipfile
from wsp.evaluate import ROOT, BASE, hash_file

HERE = ROOT / "miwsp"
DIST = HERE / "dist"
OUT = HERE / "evidence"
PATCH = "Qwen3-1.7B-MI-WSP"
INSTRUCTIONS = """# Qwen3-1.7B — mechanistic weight program

Use the exact unmodified Qwen3-1.7B source revision
70d244cc86ccca08cf5af4e1e306ecf908b1ad5e. Use Python 3.10+, PyTorch,
NumPy and safetensors. No network, GPU, inference library, adapter or test
data is needed. Keep the source directory intact. From this directory run

    sha256sum -c SHA256SUMS
    python -m miwsp.weights rebuild miwsp/release/mi ./Qwen3-1.7B-MI-WSP --base /path/to/base
    python -m miwsp.weights verify miwsp/release/mi ./Qwen3-1.7B-MI-WSP --base /path/to/base
    python -m miwsp.bitcheck miwsp/release/mi ./Qwen3-1.7B-MI-WSP --base /path/to/base

The program creates a fresh copy in a new location, checks the original
hashes, applies the listed FP32 products with per-operation BF16 rounding
and verifies the tensors against an independent reconstruction. Do not
run with Python assertions disabled. Load the resulting directory as a
normal Hugging Face checkpoint. To revert, use the original one.

The variant mi is the preselected follow-up. The other directories under
miwsp/release, if present, are controls for the study. To materialize one,
change the recipe directory plus the destination in both commands above.
The hash of each numerical program is in the corresponding recipe.
"""


def hashbytes(b):
    return hashlib.sha256(b).hexdigest()


def bundle(path, files):
    path.parent.mkdir(exist_ok=True, parents=True)
    assert not any(
        Path(k).is_absolute() or ".." in Path(k).parts or "work" in Path(k).parts
        for k in files
    )
    assert all(
        v and isinstance(v, bytes) or k.endswith("__init__.py")
        for k, v in files.items()
    )
    sums = "".join(hashbytes(v) + "  " + k + "\n" for k, v in sorted(files.items()))
    data = {**files, "SHA256SUMS": sums.encode()}
    with TemporaryDirectory(dir=path.parent) as work:
        temp = Path(work) / path.name
        with zipfile.ZipFile(temp, "x") as f:
            for k, v in sorted(data.items()):
                meta = zipfile.ZipInfo(k)
                meta.external_attr = 0o100644 << 16
                f.writestr(meta, v, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        with zipfile.ZipFile(temp) as f:
            assert f.testzip() is None
            assert set(f.namelist()) == set(data)
            assert all(f.read(k) == v for k, v in data.items())
        sha = hash_file(temp)
        if path.exists():
            if hash_file(path) != sha:
                raise FileExistsError("Will not overwrite " + str(path))
        else:
            temp.rename(path)
    path.with_suffix(".zip.sha256").write_text(sha + "  " + path.name + "\n")
    return dict(
        name=path.name, bytes=path.stat().st_size, sha256=sha, entries=len(data)
    )


def portable(root=HERE / "release", all_controls=False):
    keep = [
        "miwsp/__init__.py",
        "miwsp/weights.py",
        "miwsp/bitcheck.py",
        "wsp/__init__.py",
        "wsp/checkpoint.py",
        "wsp/evaluate.py",
        "wsp/edits.py",
        "wsp/evidence/original.sha256",
    ]
    files = {k: (ROOT / k).read_bytes() for k in keep}
    choices = root.rglob("*") if all_controls else (root / "mi").glob("*")
    for f in choices:
        if f.is_file():
            files["miwsp/release/" + str(f.relative_to(root))] = f.read_bytes()
    files["README.md"] = INSTRUCTIONS.encode()
    return files


def test(path, expected, reference=None):
    data = {}
    with TemporaryDirectory(dir=path.parent) as d:
        tmp = Path(d)
        with zipfile.ZipFile(path) as f:
            f.extractall(d)
        subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], check=True, cwd=d)
        for cmd in ("rebuild", "verify"):
            args = [
                sys.executable,
                "-m",
                "miwsp.weights",
                cmd,
                "miwsp/release/mi",
                "copy",
                "--base",
                str(BASE),
            ]
            check = subprocess.run(args, cwd=tmp, capture_output=True, text=True)
            if check.returncode:
                raise RuntimeError(check.stderr[-2000:])
            result = json.loads(check.stdout)
            assert result["verified_tensors"] == 311 and result["sha256"] == expected
            data[cmd] = result["verified_tensors"]
        extra = subprocess.run(
            [
                sys.executable,
                "-m",
                "miwsp.bitcheck",
                "miwsp/release/mi",
                "copy",
                "--base",
                str(BASE),
            ],
            cwd=tmp,
            check=True,
            capture_output=True,
            text=True,
        )
        checks = json.loads(extra.stdout)
        assert checks["compared_to_disk"] and checks["tensors"] == 311
        assert checks["changed"] == result["changed_entries"]
        data["numpy_verified"] = checks["tensors"]
        actual = {p.name: hash_file(p) for p in (tmp / "copy").iterdir() if p.is_file()}
        assert actual == expected
        if reference is not None:
            for k, sha in actual.items():
                assert hash_file(reference / k) == sha
        data["verified_files"] = len(actual)
    return data


def patch():
    from .freeze import verify
    from .release_program import DEST
    from .common import save

    verify(True)
    expected = json.loads((HERE / "release/mi/manifest.json").read_text())["sha256"]
    items = {}
    for label, controls in (("patch", False), ("controls", True)):
        f = DIST / (PATCH + "-" + label + ".zip")
        r = bundle(f, portable(all_controls=controls))
        r["extracted"] = test(f, expected, DEST)
        print(label, r, flush=True)
        items[label] = r
    save(OUT / "archives.json", items)
    verify(True)


def study():
    from .freeze import verify

    verify(True)
    assert (OUT / "archives.json").exists()
    for doc in ("README.md", "REPRODUCE.md", "RESULTS.md"):
        assert (HERE / doc).exists()
    keep = [
        *HERE.glob("*.py"),
        *HERE.glob("*.md"),
        HERE / "chosen.json",
        HERE / ".gitignore",
    ]
    for k in ("release", "figures", "evidence"):
        keep.extend((HERE / k).rglob("*"))
    # Supply previous source dependencies and their original lock.
    prior = ROOT / "wsp"
    keep.extend(prior.glob("*.py"))
    keep.extend(prior.glob("*.md"))
    keep.extend((prior / "release").rglob("*"))
    keep.extend((prior / "evidence").rglob("*"))
    keep.extend((prior / "exploration").rglob("*"))
    keep.extend((prior / "figures").rglob("*"))
    include = {
        str(p.relative_to(ROOT)): p.read_bytes()
        for p in keep
        if p.is_file() and "__pycache__" not in p.parts
    }
    include["README.md"] = (
        b"# Qwen3-1.7B weight studies\n\nStart at [the follow-up](miwsp/README.md) or [the original study](wsp/README.md).\n"
    )
    f = DIST / (PATCH + "-study.zip")
    r = bundle(f, include)
    print("study", r, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("action", choices=["patch", "study"])
    args = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    (patch if args.action == "patch" else study)()
