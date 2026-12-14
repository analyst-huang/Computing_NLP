"""Give every frozen control the same portable distribution as the primary."""

import argparse
import io
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

from .evaluate import BASE, ROOT, LOCK, hash_file
from .package import OUT, NOTE, fileset, digest

CAPTIONS = {
    "opening": "Only the sparse addition to the block-16 MLP is present.",
    "arguments": "Only the two sparse additions to the block-20 MLP are present.",
    "no_sequence": "All three sparse additions are present. The waiting cell remains original.",
    "random": "Negative control. A fixed permutation shuffles the write vectors. Use only for diagnostics.",
}


def controls(lock):
    common = {k: v for k, v in fileset("patch").items() if not k.startswith("wsp/release/")}
    for name, text in CAPTIONS.items():
        data = dict(common)
        data.update(
            {
                str(f.relative_to(ROOT)): f.read_bytes()
                for f in (ROOT / "wsp/release" / name).glob("*")
                if f.is_file()
            }
        )
        for rel, raw in data.items():
            expected = lock["sources"].get(rel, lock["evidence"].get(rel))
            if expected != digest(raw):
                raise ValueError(f"Unsealed file {rel}")
        note = NOTE.replace("# Qwen3-1.7B WSP", f"# Qwen3-1.7B WSP · {name}")
        note = note.replace(
            "This is the frozen primary weight edit.",
            f"{text}\nThis checkpoint is a frozen diagnostic control.",
        )
        note = note.replace("wsp/release/primary", f"wsp/release/{name}")
        note = note.replace("./Qwen3-1.7B-WSP", f"./Qwen3-1.7B-WSP-{name}")
        data["README.md"] = note.encode()
        data["SHA256SUMS"] = "".join(f"{digest(data[k])}  {k}\n" for k in sorted(data)).encode()
        stream = io.BytesIO()
        with zipfile.ZipFile(stream, "w") as z:
            for key, raw in sorted(data.items()):
                info = zipfile.ZipInfo(key)
                info.external_attr = 0o100644 << 16
                z.writestr(info, raw, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9)
        path = OUT / f"Qwen3-1.7B-WSP-{name}.zip"
        buf = stream.getvalue()
        if not path.exists():
            with path.open("xb") as fp:
                fp.write(buf)
        if path.read_bytes() != buf:
            raise FileExistsError(path)
        checksum = path.with_suffix(".zip.sha256")
        target = f"{digest(buf)}  {path.name}\n"
        if not checksum.exists():
            with checksum.open("x") as fp:
                fp.write(target)
        assert checksum.read_text() == target


def check(name, path, lock, rebuild):
    meta = lock["models"]["edited" if name == "primary" else name]
    folder = Path("wsp/release") / name
    record = dict(filename=path.name, sha256=hash_file(path), size=path.stat().st_size)
    with zipfile.ZipFile(path) as z:
        assert z.testzip() is None
        sums = {
            s.split(maxsplit=1)[1]: s.split()[0] for s in z.read("SHA256SUMS").decode().splitlines()
        }
        assert set(z.namelist()) == set(sums) | {"SHA256SUMS"}
        assert len(z.namelist()) == len(sums) + 1
        for key, expected in sums.items():
            if key != "README.md":
                assert expected == lock["sources"].get(key, lock["evidence"].get(key))
            assert digest(z.read(key)) == expected
        manifest = json.loads(z.read(str(folder / "manifest.json")))
        assert meta["sha256"].items() <= manifest["checkpoint_sha256"].items()
        record.update(
            recipe_sha256=manifest["recipe_sha256"], changed_entries=manifest["changed_entries"]
        )
        if rebuild:
            # Import the extracted package from a fresh location without the research workspace.
            with TemporaryDirectory(dir=ROOT / "wsp/work", prefix="archive-test-") as d:
                z.extractall(d)
                dest = Path(d) / "copy"
                env = dict(os.environ)
                env.pop("PYTHONPATH", None)
                for phase in ("rebuild", "verify"):
                    cmd = [
                        sys.executable,
                        "-m",
                        "wsp.checkpoint",
                        phase,
                        str(folder),
                        str(dest),
                        "--base",
                        str(BASE),
                    ]
                    subprocess.run(cmd, cwd=d, check=True, env=env, stdout=subprocess.DEVNULL)
                actual = {p.name: hash_file(p) for p in dest.iterdir() if p.is_file()}
                assert actual == manifest["checkpoint_sha256"]
                record.update(
                    identical_files=len(actual), verified_tensors=manifest["verified_tensors"]
                )
    print(
        name,
        record["size"],
        record["sha256"],
        record.get("identical_files", "checksums only"),
        flush=True,
    )
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    lock = json.loads(LOCK.read_text())
    assert set(lock["models"]) == set(CAPTIONS) | {"base", "edited"}
    OUT.mkdir(exist_ok=True, parents=True)
    controls(lock)
    paths = {"primary": OUT / "Qwen3-1.7B-WSP-patch.zip"}
    paths.update({k: OUT / f"Qwen3-1.7B-WSP-{k}.zip" for k in CAPTIONS})
    if args.rebuild:
        (ROOT / "wsp/work").mkdir(exist_ok=True)
    out = {k: check(k, p, lock, args.rebuild) for k, p in paths.items()}
    if args.rebuild:
        (ROOT / "wsp/evidence/patches.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
