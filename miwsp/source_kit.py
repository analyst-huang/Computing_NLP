"""Optional portable reconstruction starting with stored construction observations.

The kit deliberately omits factors and every edited or original model. A
hash-checked copy is unpacked and run offline against the supplied original.
No benchmark runner, development completions or confirmation data are used.
The embedded Python project imports the local Qwen formatter dependency.
"""

from argparse import ArgumentParser
from tempfile import TemporaryDirectory
from pathlib import Path
import json, os, subprocess, sys, zipfile, shutil
from .common import ROOT, BASE, HOME, OUT, RELEASE, digest, save
from .freeze import verify
from .summary import get

DIST = HOME / "dist"
KIT = DIST / "Qwen3-1.7B-MI-WSP-construction.zip"
DOC = """# Re-derive the intervention without the patch

Extract to a clean directory. Use the study's Python environment and local
formatter package. This archive contains saved construction observations,
source, component names and expected digests. It contains no model weights,
published factors, benchmark data, adapter or development completions.

Place or link the original checkpoint at models/Qwen3-1.7B inside the
extracted directory. Run the following from that directory. The destination
must be new. Leave assertions enabled.

    python -m miwsp.rederive ./recovered

The derivation uses the original tensors and all required saved construction
observations. It verifies each program against expected digests and the final
weight fingerprint. You can reconstruct a separate model using

    python -m miwsp.weights rebuild recovered/mi ./materialized
    python -m miwsp.bitcheck recovered/mi ./materialized

Only load a trusted copy of this archive with a verified checksum. The
observations are local PyTorch tensor containers. This verifies arithmetic
from saved inputs. It does not regenerate earlier activations, nor show
portability across BLAS and PyTorch versions. Use the compact patch for
portable deployment.
"""


def contents():
    report = get(OUT / "construction-inputs.json")
    sealed = verify()
    refs = get(RELEASE / "compiled.json")
    assert refs["original"] != refs["variants"]["mi"]["sha256"]
    files = {}

    def add(p):
        key = str(p.relative_to(ROOT))
        assert key not in files and p.is_file() and p.resolve() == p
        files[key] = p

    # Additional reports may add analysis scripts after confirmation. Keep
    # the kit reproducible and use the two sealed lists of sources only.
    original = get(ROOT / "wsp/evidence/LOCK.json")
    for key in sorted(
        set(sealed["sources"]) | set(sealed["prior"]) | set(original["sources"])
    ):
        q = Path(key)
        if q.suffix == ".py" and q.parent in (Path("miwsp"), Path("wsp")):
            add(ROOT / key)
    add(HOME / "chosen.json")
    add(ROOT / "wsp/evidence/original.sha256")
    observed = {}
    for k, r in report["inputs"].items():
        p = ROOT / k
        assert p.resolve().is_relative_to(ROOT) and p.stat().st_size == r["bytes"]
        observed[k] = r["sha256"]
        if k.startswith("models/Qwen3-1.7B/"):
            continue
        assert k.startswith(("miwsp/work/", "miwsp/evidence/"))
        assert not k.startswith(
            (
                "miwsp/work/plans/",
                "miwsp/work/free/",
                "miwsp/work/session/",
                "miwsp/work/protocol/",
                "miwsp/evidence/programs/",
            )
        )
        assert p.suffix in (".pt", ".json")
        add(p)
    for key, p in files.items():
        sha = digest(p)
        if key in sealed["sources"]:
            assert sha == sealed["sources"][key]
        if key in observed:
            assert observed[key] == sha
        else:
            observed[key] = sha
    expected = {}
    for name, variant in refs["variants"].items():
        fh = {
            s: digest(RELEASE / name / s)
            for s in ("factors.safetensors", "recipe.json")
        }
        assert fh["recipe.json"] == variant["recipe"]
        expected[name] = dict(files=fh, operations=variant["operations"])
    meta = dict(
        inputs=observed,
        source=refs["original"],
        published=refs["variants"]["mi"]["sha256"],
        programs=expected,
    )
    return files, meta


def info(name):
    x = zipfile.ZipInfo(name)
    x.external_attr = 0o100644 << 16
    x.compress_type = zipfile.ZIP_DEFLATED
    return x


def build(files, meta):
    DIST.mkdir(exist_ok=True)
    if KIT.exists():
        return
    with TemporaryDirectory(dir=DIST) as td:
        stage = Path(td) / KIT.name
        total = 0
        with zipfile.ZipFile(stage, "x", allowZip64=True) as arc:
            arc.writestr(info("README.md"), DOC)
            arc.writestr(
                info("miwsp/reconstruction.json"), json.dumps(meta, indent=2) + "\n"
            )
            for j, (f, path) in enumerate(sorted(files.items())):
                with path.open("rb") as src, arc.open(
                    info(f), "w", force_zip64=True
                ) as dst:
                    shutil.copyfileobj(src, dst, length=2**20)
                total += path.stat().st_size
                if j % 32 == 0:
                    print(j, len(files), total, flush=True)
        if KIT.exists():
            raise FileExistsError(KIT)
        stage.rename(KIT)
    sha = digest(KIT)
    KIT.with_suffix(".zip.sha256").write_text(sha + "  " + KIT.name + "\n")


def test(files, meta):
    if not KIT.is_file():
        raise FileNotFoundError(KIT)
    sha = digest(KIT)
    assert sha == KIT.with_suffix(".zip.sha256").read_text().split()[0]
    with TemporaryDirectory(dir=DIST) as td:
        root = Path(td)
        with zipfile.ZipFile(KIT) as z:
            expected = {"README.md", "miwsp/reconstruction.json", *files}
            assert len(expected) == len(z.namelist()) and set(z.namelist()) == expected
            assert DOC == z.read("README.md").decode()
            assert meta == json.loads(z.read("miwsp/reconstruction.json"))
            z.extractall(root)
        target = root / "models/Qwen3-1.7B"
        target.parent.mkdir()
        target.symlink_to(BASE.resolve(), target_is_directory=True)
        assert all(digest(root / f) == sha for f, sha in meta["inputs"].items())
        assert not list((root / "miwsp").rglob("*.safetensors"))
        assert not list((root / "wsp").rglob("*.safetensors"))
        dest = root / "output"
        subprocess.run(
            [sys.executable, "-m", "miwsp.rederive", str(dest)],
            cwd=root,
            check=True,
            env=dict(
                os.environ, PYTHONPATH="", CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1"
            ),
        )
        recovered = 0
        for name, p in meta["programs"].items():
            for f, h in p["files"].items():
                assert digest(dest / name / f) == h == digest(RELEASE / name / f)
                recovered += 1
        result = dict(
            name=KIT.name,
            sha256=sha,
            bytes=KIT.stat().st_size,
            inputs=get(OUT / "construction-inputs.json")["bytes"],
            entries=len(expected),
            recovered_files=recovered,
            programs=len(meta["programs"]),
            fingerprint=meta["published"],
        )
        save(OUT / "source-kit.json", result)
        print(json.dumps(result))


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = ArgumentParser()
    p.add_argument("--test-only", action="store_true")
    a = p.parse_args()
    files, meta = contents()
    if not a.test_only:
        build(files, meta)
    test(files, meta)
    verify()
