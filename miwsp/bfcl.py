"""Run a single frozen follow-up without modifying either original study.

The five scripts, evaluation driver and paired analysis are copied byte
for byte. A second project mirror uses a separate precommitment, benchmark
directory and output files. Nothing here ever constructs a candidate.
"""

import shutil, subprocess, sys, json
from pathlib import Path
from wsp.evaluate import hash_file

ROOT = Path(__file__).resolve().parents[1]
HOME = ROOT / "miwsp"
E = HOME / "evidence"
WRK = HOME / "work/protocol"
OUT = WRK / "wsp/evidence"
OLD = ROOT / "wsp"
LOCK = E / "LOCK.json"
MODEL = ROOT / "models/Qwen3-1.7B-MI-WSP"


def identical(p, q):
    q.parent.mkdir(parents=True, exist_ok=True)
    if not q.exists():
        shutil.copyfile(p, q)
    assert hash_file(p) == hash_file(q)


def link(target, alias):
    alias.parent.mkdir(exist_ok=True, parents=True)
    if not alias.is_symlink():
        alias.symlink_to(target.resolve(strict=True), target_is_directory=True)
    assert target.resolve(strict=True) == alias.resolve(strict=True)


def invoke(project, *args):
    cmd = [sys.executable, "-m", *map(str, args)]
    print("Executing", *cmd, "in", project, flush=True)
    subprocess.run(cmd, cwd=project, check=True)


def layout(dst, info):
    # evaluate.setup compares a resolved symlink to the literal directory.
    # Its targets must be real directories. Link only their children.
    link(ROOT / "models", dst / "models")
    for path in ("config", "third_party"):
        parent = dst / path
        parent.mkdir(parents=True, exist_ok=True)
        assert parent.resolve() == parent
        for item in (ROOT / path).iterdir():
            target = parent / item.name
            if not target.is_symlink():
                target.symlink_to(
                    item.resolve(strict=True), target_is_directory=item.is_dir()
                )
            assert target.resolve(strict=True) == item.resolve(strict=True)
    for f, h in info["scripts"].items():
        rel = f"scripts/{f}.py"
        identical(ROOT / rel, dst / rel)
        assert hash_file(dst / rel) == h
    for name in ("__init__", "evaluate", "benchmark", "formats", "paired", "probe"):
        rel = f"wsp/{name}.py"
        identical(ROOT / rel, dst / rel)


def prepare():
    assert LOCK.exists()
    invoke(ROOT, "miwsp.freeze", "--heavy")
    info = json.loads(LOCK.read_text())
    layout(WRK, info)
    identical(LOCK, OUT / "LOCK.json")
    identical(OLD / "evidence/inference.json", OUT / "inference.json")
    # Only the paired analysis can reference the earlier completed runs.
    cfg = json.loads((HOME / "chosen.json").read_text())
    for original in cfg["reference"]:
        link(OLD / f"work/bench/{original}", WRK / f"wsp/work/bench/{original}")
    return info, cfg


def confirm():
    state, cfg = prepare()
    events = WRK / "wsp/work/bench/mi/events.jsonl"
    for scope in state["models"]["mi"]["scope"]:
        if scope == "dialog":
            # Long-running dialogue launch and recovery have their own entry point.
            continue
        assert scope in ("single", "subset")
        for op in (scope, "score-" + scope):
            prior = (
                [json.loads(s) for s in events.read_text().splitlines()]
                if events.exists()
                else []
            )
            if any(r["phase"] == op and r["returncode"] == 0 for r in prior):
                print("Completed previously", op, flush=True)
            else:
                invoke(WRK, "wsp.evaluate", "mi", op, "--checkpoint", MODEL)
        for ref in cfg["reference"]:
            invoke(WRK, "wsp.benchmark", scope, "--base", ref, "--edit", "mi")
            for suffix in ("csv", "json"):
                path = f"bfcl-{scope}-{ref}-vs-mi.{suffix}"
                identical(OUT / path, E / path)
    # Progress on dialogues may have been appended since the single-turn runs.
    record = E / "bfcl-events.jsonl"
    before = [
        r
        for r in events.read_bytes().splitlines(keepends=True)
        if json.loads(r)["phase"] not in ("dialog", "score")
    ]
    if not record.exists():
        record.write_bytes(b"".join(before))
    assert record.read_bytes() == b"".join(before)
    assert events.read_bytes().startswith(record.read_bytes())
    invoke(ROOT, "miwsp.freeze", "--heavy")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    confirm()
