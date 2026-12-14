"""Run the project's unchanged BFCL scripts in an isolated project mirror.

Launch from the repo using .venv/bin/python -m wsp.evaluate NAME PHASE.
The only model-dependent input is the checkpoint link. No benchmark results
travel back to the programs which choose the edits.
"""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / "wsp/work/bench"
SCRIPTS = ["run_baseline", "score_baseline", "full_single", "full_dialog", "score_full"]
BASE = ROOT / "models/Qwen3-1.7B"
LOCK = ROOT / "wsp/evidence/LOCK.json"
PHASES = ["subset", "single", "dialog", "score-subset", "score-single", "score"]


def hash_file(file):
    h = hashlib.sha256()
    with file.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def setup(name, checkpoint):
    if not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError(name)
    checkpoint = checkpoint.resolve(strict=True)
    home = WORK / name
    for sub in ["scripts", "models", "outputs/full", "outputs/subset", "logs"]:
        (home / sub).mkdir(parents=True, exist_ok=True)
    for rel, target in [
        ("models/Qwen3-1.7B", checkpoint),
        ("config", ROOT / "config"),
        ("third_party", ROOT / "third_party"),
    ]:
        p = home / rel
        if not p.is_symlink():
            p.symlink_to(target, target_is_directory=True)
        if p.resolve(strict=True) != target:
            raise ValueError(p)
    for path in BASE.iterdir():
        if path.is_file() and not path.name.endswith(".safetensors"):
            if hash_file(path) != hash_file(checkpoint / path.name):
                raise ValueError(f"Configuration or tokenizer differs: {path}")
    for stem in SCRIPTS:
        rel = f"scripts/{stem}.py"
        dest = home / rel
        if not dest.exists():
            shutil.copyfile(ROOT / rel, dest)
        if hash_file(dest) != hash_file(ROOT / rel):
            raise RuntimeError(f"Script mismatch: {rel}")
    info = {
        "model": str(checkpoint),
        "sha256": {p.name: hash_file(p) for p in sorted(checkpoint.glob("*.safetensors"))},
        "scripts": {s: hash_file(home / f"scripts/{s}.py") for s in SCRIPTS},
    }
    meta = home / "evidence.json"
    if meta.exists() and json.loads(meta.read_text()) != info:
        raise RuntimeError("Cannot mix checkpoints, programs or inputs")
    meta.write_text(json.dumps(info, indent=2) + "\n")
    return home


def check_locked(home, phase):
    """Only allow benchmark evaluation of predeclared, hashed checkpoints."""
    info = json.loads((home / "evidence.json").read_text())
    if not LOCK.exists() and info["model"] == str(BASE.resolve()) and not phase.startswith("score"):
        return  # Baseline generation is allowed in parallel with probe work.
    locked = json.loads(LOCK.read_text())
    if info["scripts"] != locked["scripts"]:
        raise ValueError("Evaluation scripts changed after freeze")
    tags = [k for k, r in locked["models"].items() if info["sha256"] == r["sha256"]]
    if not tags:
        raise ValueError("Checkpoint not in the frozen set")
    if home.name in locked["models"] and home.name not in tags:
        raise ValueError("Benchmark directory is reserved for a different checkpoint")
    needed = {"single", "dialog"} if phase == "score" else {phase.removeprefix("score-")}
    if not any(needed <= set(locked["models"][k]["scope"]) for k in tags):
        raise ValueError("The study did not schedule this checkpoint for this phase")


def single_scoring(home, env):
    # The full protocol's scorer waits for dialogues. Use the identical
    # single-turn categories and invocation for earlier component readouts.
    root = home / "outputs/full"
    env.update(BFCL_PROJECT_ROOT=str(root), OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    manifest = json.loads((root / "single_ids.json").read_text())
    model = "Qwen/Qwen3-1.7B-FC"
    result = root / "result" / model.replace("/", "_")
    for category, expected in manifest.items():
        (path,) = result.rglob(f"BFCL_v4_{category}_result.json")
        with path.open() as f:
            rows = [json.loads(line) for line in f if line.strip()]
        if (
            len(expected) != len(set(expected))
            or Counter(r["id"] for r in rows) != Counter(expected)
            or any("traceback" in r for r in rows)
        ):
            raise ValueError(f"Single-turn coverage failure: {category}")
    cfg = json.loads((root / "run_config.json").read_text())
    if cfg["manifest_sha256"] != hash_file(root / "single_ids.json"):
        raise ValueError("Manifest mismatch")
    return [
        sys.executable,
        "-m",
        "bfcl_eval.eval_checker.eval_runner",
        "--model",
        model,
        "--test-category",
        *manifest,
    ]


def execute(name, checkpoint, phase):
    home = setup(name, checkpoint)
    check_locked(home, phase)
    env = dict(
        os.environ,
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        BFCL_PROJECT_ROOT=str(home / "outputs/subset"),
    )
    if phase == "score-single":
        cmd = single_scoring(home, env)
    else:
        script = {
            "subset": "run_baseline",
            "single": "full_single",
            "dialog": "full_dialog",
            "score-subset": "score_baseline",
            "score": "score_full",
        }[phase]
        cmd = [sys.executable, f"scripts/{script}.py"]
    start = time.time()
    logfile = home / f"logs/{phase}.log"
    with logfile.open("ab") as f:
        print("Running", name, phase, "log", logfile, flush=True)
        run = subprocess.run(cmd, env=env, cwd=home, stdout=f, stderr=subprocess.STDOUT)
    with (home / "events.jsonl").open("a") as f:
        f.write(
            json.dumps(
                {"start": start, "end": time.time(), "phase": phase, "returncode": run.returncode}
            )
            + "\n"
        )
    run.check_returncode()
    print("Completed", name, phase, f"{time.time()-start:.1f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("phase", choices=PHASES)
    ap.add_argument("--checkpoint", type=Path, default=BASE)
    args = ap.parse_args()
    execute(args.name, args.checkpoint, args.phase)
