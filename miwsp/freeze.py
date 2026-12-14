"""Separate pre-confirmation commitment for the follow-up study."""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from .common import ROOT, BASE, WORK, OUT, RELEASE, HOME, digest, torch, save
from .weights import audit, check_origin
from .release_program import DEST, configuration
from .separation import dataset

LOCK = OUT / "LOCK.json"
PRIOR = ROOT / "wsp/evidence/LOCK.json"
PRIOR_ID = "0e9321f46ef128dfa5770576708b413c74bd958394d1240443346e476071f4e2"


def hashes(files):
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(files) if p.is_file()}


def verify_files(table):
    for s, h in table.items():
        if digest(ROOT / s) != h:
            raise RuntimeError(f"File differs from pre-declared digest: {s}")


def upstream():
    assert digest(PRIOR) == PRIOR_ID
    old = json.loads(PRIOR.read_text())
    verify_files(old["sources"])
    verify_files(old["bfcl_python"])
    for stem, sha in old["scripts"].items():
        assert digest(ROOT / "scripts" / (stem + ".py")) == sha
    return old


def heavy():
    check_origin(BASE)
    verified = audit(BASE, DEST, RELEASE / "mi")
    assert verified["verified_tensors"] == 311
    actual = {p: d for p, d in verified["sha256"].items() if p.endswith(".safetensors")}
    assert len(actual) == 2
    return actual


def verify(checkpoint=False):
    sealed = json.loads(LOCK.read_text())
    assert digest(LOCK) == LOCK.with_suffix(".sha256").read_text().split()[0]
    old = upstream()
    assert sealed["scripts"] == old["scripts"]
    for field in ("files", "sources", "prior", "evidence"):
        verify_files(sealed[field])
    if checkpoint:
        assert heavy() == sealed["models"]["mi"]["sha256"]
    return sealed


def unused():
    assert not LOCK.exists() and not LOCK.with_suffix(".sha256").exists()
    for file in (WORK / "free").glob("*/*--*.jsonl"):
        assert (
            file.stem.split("--")[-1] not in ("plain", "xtest", "xnew", "xfamiliar")
            and "--hold_" not in file.name
        )
    assert not list((WORK / "session").glob("*/new"))
    assert not list(OUT.glob("sessions-*--new.json"))
    for pattern in (
        "*--hold_*",
        "*--plain.*",
        "*--xtest.*",
        "*--xnew.*",
        "*--xfamiliar.*",
    ):
        assert not list((WORK / "free").rglob(pattern))
        assert not list(OUT.glob("free-" + pattern))
    for kind in ("confirm", "additional", "reuse"):
        assert not list(OUT.glob("paired-" + kind + "-*"))
    assert not (WORK / "protocol").exists()
    assert not list(OUT.glob("ordinary-*.json"))
    assert not (WORK / "literal_copy").exists()
    assert not list(OUT.glob("literal-copy-*.json"))


def seal():
    unused()
    old = upstream()
    from .archive_trials import BACKUP, RECORD, index, check
    from .weights import read as read_program
    from .staging import compare

    archived = json.loads(RECORD.read_text())
    assert archived == index()
    check(archived, BACKUP)
    original = ROOT / "wsp/evidence"
    assert json.loads((OUT / "separation.json").read_text()) == json.loads(
        json.dumps(dataset())
    )
    cfg = configuration()
    records = json.loads((RELEASE / "compiled.json").read_text())
    # The actual released matrices must be the same as one complete
    # development run. Re-selection from confirmation logs is prohibited.
    mirror = cfg["development_mirror"]
    assert mirror in archived
    from .registry import verify as verify_registry

    verify_registry(mirror)
    compare(read_program(RELEASE / "mi"), read_program(BACKUP / mirror))
    assert cfg["development_panels"]
    for key in cfg["development_panels"]:
        evidence = json.loads((OUT / f"free-cuda-{mirror}--{key}.json").read_text())
        assert evidence["info"]["weights"] == records["variants"]["mi"]["sha256"]
        assert evidence["output_sha256"] == digest(
            WORK / "free/cuda" / f"{mirror}--{key}.jsonl"
        )
    tags = set(records["variants"]) | {"base", "primary"}
    assert set(cfg["confirmation"]) <= tags and {"mi", "primary", "base"} <= set(
        cfg["confirmation"]
    )
    assert cfg["scope"] in (
        ["single"],
        ["single", "subset"],
        ["single", "subset", "dialog"],
    )
    assert set(cfg["reference"]) <= {"base", "edited"}
    pinned = hashes(
        list(RELEASE.rglob("*"))
        + [
            HOME / k
            for k in (
                "PLAN.md",
                "DECISION.md",
                "SELECTION.md",
                "READING.md",
                "chosen.json",
            )
        ]
    )
    previous = hashes(
        [
            PRIOR,
            original / "inference.json",
            original / "original.sha256",
            *list((ROOT / "wsp/release/primary").glob("*")),
        ]
    )
    if "dialog" in cfg["scope"]:
        from .mirror_dialog import LIBRARY

        previous.update(hashes(ROOT / "wsp" / (k + ".py") for k in LIBRARY))
    from .bfcl_controls import checkpoints

    controls = checkpoints()
    info = dict(
        created_utc=datetime.now(timezone.utc).isoformat(),
        purpose="Fixed follow-up study",
        controls=cfg["confirmation"],
        models={"mi": dict(scope=cfg["scope"], sha256=heavy()), **controls},
        scripts=old["scripts"],
        sources=hashes(HOME.glob("*.py")),
        files=pinned,
        prior=previous,
        evidence=hashes(OUT.rglob("*")),
    )
    unused()
    save(LOCK, info)
    LOCK.with_suffix(".sha256").write_text(
        digest(LOCK) + "  miwsp/evidence/LOCK.json\n"
    )
    return verify()


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--seal", action="store_true")
    ap.add_argument("--heavy", action="store_true")
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(4)
    state = seal() if a.seal else verify(a.heavy)
    print(
        "Verified",
        digest(LOCK),
        state["created_utc"],
        len(state["sources"]),
        len(state["evidence"]),
    )
