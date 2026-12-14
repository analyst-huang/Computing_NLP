"""Preserve numerical factors for staged development counterfactuals.

Retain the actual vectors used, even for failed hypotheses. Operations that
never left a temporary screen are specified by their generators and metadata.
No response, dataset, tokenizer or original model file is archived here.
"""

from argparse import ArgumentParser
import json, shutil
from .common import OUT, WORK, save, digest
from .staging import compare
from .weights import read

RECORD = OUT / "staged-programs.json"
BACKUP = OUT / "programs"
LIVE = WORK / "plans"


def index():
    results = {}
    for tag in sorted(OUT.glob("stage-*.json")):
        folder = LIVE / tag.stem
        assert folder.is_dir()
        assert digest(tag) == digest(folder / "recipe.json")
        ops = read(folder)
        r = json.loads(tag.read_text())
        refs = {}
        for suffix in ("recipe.json", "factors.safetensors"):
            f = folder / suffix
            refs[suffix] = digest(f)
        assert refs["factors.safetensors"] == r["factors_sha256"]
        results[tag.stem] = dict(
            recipe=r["description"], operations=len(ops), sha256=refs
        )
    assert set(results) == {x.name for x in LIVE.glob("stage-*") if x.is_dir()}
    return results


def check(info, root):
    assert info
    for tag, r in info.items():
        assert tag.startswith("stage-") and tag[6:].replace("-", "").isalnum()
        for k, sha in r["sha256"].items():
            assert k in ("recipe.json", "factors.safetensors")
            assert digest(root / tag / k) == sha
        assert len(read(root / tag)) == r["operations"]


def copy(info, src, dst):
    check(info, src)
    for key, r in info.items():
        path = dst / key
        path.mkdir(exist_ok=True, parents=True)
        for fn, sha in r["sha256"].items():
            f = path / fn
            if not f.exists():
                shutil.copyfile(src / key / fn, f)
            assert digest(f) == sha
        compare(read(src / key), read(path))
    check(info, dst)


def remember():
    assert not (OUT / "LOCK.json").exists()
    info = index()
    copy(info, LIVE, BACKUP)
    save(RECORD, info)
    return info


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("op", choices=("verify", "restore", "archive"))
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions.")
    info = remember() if a.op == "archive" else json.loads(RECORD.read_text())
    if a.op == "restore":
        copy(info, BACKUP, LIVE)
    check(info, BACKUP)
    print(
        "verified",
        len(info),
        "programs",
        sum(t["operations"] for t in info.values()),
        "operations",
    )
