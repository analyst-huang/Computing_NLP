"""Re-derive all factors in a clean copy without reading any released factors.

The package contains construction observations, original code, the list of
chosen component names and expected digests. This program requires the
original Qwen checkpoint. Its new output directory must not already exist.
"""

from argparse import ArgumentParser
from pathlib import Path
import os, json, subprocess, sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "miwsp"
KIT = HOME / "reconstruction.json"


def assemble_fresh(path, config, expected):
    from .common import BASE, model_at, digest, torch
    from .weights import check_origin, export, variant
    from .release_program import assemble
    from .free import fingerprint

    assert torch.get_grad_enabled() is False
    check_origin(BASE)
    m = model_at()
    assert (
        m.device.type == "cpu" and torch.get_num_threads() == config["compiler_threads"]
    )
    original = fingerprint(m)
    assert original == expected["source"]
    arms = assemble(m, config)
    assert arms.keys() == expected["programs"].keys()
    for name, (ops, description) in arms.items():
        where = path / name
        export(where, ops, description)
        reference = expected["programs"][name]
        assert len(ops) == reference["operations"]
        for file, sha in reference["files"].items():
            assert digest(where / file) == sha, (name, file)
        print(name, len(ops), flush=True)
    with variant(m, arms["mi"][0]):
        assert fingerprint(m) == expected["published"]
    assert fingerprint(m) == original
    print("Recovered", expected["published"], flush=True)


def rederive(dest):
    from hashlib import sha256

    def digest(p):
        h = sha256()
        with open(p, "rb") as f:
            for data in iter(lambda: f.read(2**20), b""):
                h.update(data)
        return h.hexdigest()

    expected = json.loads(KIT.read_text())
    for file, h in expected["inputs"].items():
        assert digest(ROOT / file) == h, file
    for folder in (
        "release",
        "work/plans",
        "evidence/programs",
        "work/free",
        "work/protocol",
    ):
        assert not (HOME / folder).exists()
    config = json.loads((HOME / "chosen.json").read_text())
    count = str(config["compiler_threads"])
    if dest.exists():
        raise FileExistsError(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    env = dict(
        os.environ,
        OMP_NUM_THREADS=count,
        MKL_NUM_THREADS=count,
        MI_THREADS=count,
        CUDA_VISIBLE_DEVICES="",
        PYTHONPATH="",
        TOKENIZERS_PARALLELISM="false",
        HF_HUB_OFFLINE="1",
        PYTHONUNBUFFERED="1",
    )
    with TemporaryDirectory(dir=dest.parent) as tmp:
        sub = Path(tmp) / "factors"
        sub.mkdir()
        command = [sys.executable, "-m", "miwsp.rederive", "--process", str(sub)]
        subprocess.run(command, cwd=ROOT, env=env, check=True)
        if dest.exists():
            raise FileExistsError(dest)
        sub.rename(dest)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    parser = ArgumentParser()
    parser.add_argument("destination", type=Path)
    parser.add_argument("--process", action="store_true")
    args = parser.parse_args()
    if args.process:
        assemble_fresh(
            args.destination,
            json.loads((HOME / "chosen.json").read_text()),
            json.loads(KIT.read_text()),
        )
    else:
        rederive(args.destination.resolve())
