"""Post-seal packaging correction. Keep all sealed sources untouched.

The first test of the large isolated reconstruction kit raised
AttributeError in a validation assertion. Its PyTorch predicate used 'get'
instead of 'is'. The standalone kit includes this one-token correction.
Only its local digest of the verification script changes. None of the
data, derivation code, weight recipes, outputs or their hashes can change.
"""

from argparse import ArgumentParser
from tempfile import TemporaryDirectory
from pathlib import Path
import hashlib, json, os, shutil, subprocess, sys
from .common import BASE, OUT, save
from .source_kit import contents, build, test, verify

KEY = "miwsp/rederive.py"


def inputs(tmp):
    files, meta = contents()
    raw = files[KEY].read_bytes()
    before = b"assert torch.get_grad_enabled() is False"
    after = b"assert torch.is_grad_enabled() is False"
    assert raw.count(before) == 1
    fixed = raw.replace(before, after)
    check = tmp / "rederive.py"
    check.write_bytes(fixed)
    files[KEY] = check
    report = dict(
        file=KEY,
        old=before.decode(),
        new=after.decode(),
        sealed=hashlib.sha256(raw).hexdigest(),
        packed=hashlib.sha256(fixed).hexdigest(),
    )
    assert report["sealed"] == meta["inputs"][KEY]
    meta["inputs"][KEY] = report["packed"]
    meta["verification_fix"] = report
    return files, meta


def smoke(root, files, meta):
    # This check uses symlinks for the large input captures. The final
    # extraction check uses real files and no preexisting local caches.
    for key, path in files.items():
        target = root / key
        target.parent.mkdir(exist_ok=True, parents=True)
        if key.endswith(".pt"):
            target.symlink_to(path.resolve())
        else:
            shutil.copyfile(path, target)
    (root / "models").mkdir()
    (root / "models/Qwen3-1.7B").symlink_to(BASE.resolve(), target_is_directory=True)
    (root / "miwsp/reconstruction.json").write_text(json.dumps(meta))
    subprocess.run(
        [sys.executable, "-m", "miwsp.rederive", str(root / "new")],
        check=True,
        cwd=root,
        env=dict(
            os.environ, HF_HUB_OFFLINE="1", CUDA_VISIBLE_DEVICES="", PYTHONPATH=""
        ),
    )


def main():
    if not __debug__:
        raise RuntimeError("Enable assertions")
    a = ArgumentParser()
    flags = a.add_mutually_exclusive_group()
    flags.add_argument("--smoke", action="store_true")
    flags.add_argument("--test-only", action="store_true")
    opts = a.parse_args()
    with TemporaryDirectory() as d:
        tmp = Path(d)
        files, meta = inputs(tmp)
        if opts.smoke:
            smoke(tmp / "isolated", files, meta)
        else:
            if not opts.test_only:
                build(files, meta)
            test(files, meta)
            save(OUT / "source-kit-correction.json", meta["verification_fix"])
        verify()


if __name__ == "__main__":
    main()
