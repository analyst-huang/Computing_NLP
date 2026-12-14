"""Drive only the already-supported, isolated resumption steps.

Entry points are a *failed* queue with no progress, or a fresh locked origin.
Stop on any new exception, missing or duplicate sidecar, checkpoint mismatch,
absence of a logged nonzero return code, or the requested staging bound.
Never import a diagnostic replay. The final queue requires a separate,
explicit handoff, and the old origin still has to run all unresolved items.
"""

from argparse import ArgumentParser
import json
import os
import subprocess
import sys

from .continuity import snapshot, tags
from .deferred import RESULT, failed, label, parse, prepare, read, verify_runner
from .evaluate import ROOT, WORK


def invoke(args, stdout=None):
    s = subprocess.run(
        [sys.executable, "-m", *args],
        cwd=ROOT,
        env=dict(os.environ, PYTHONUNBUFFERED="1"),
        stdout=stdout,
        stderr=subprocess.STDOUT,
    )
    return s.returncode


def origin(name):
    home = label(name)
    before = tags(home / RESULT)
    assert not before
    assert not (home / "pending.json").exists()
    events = list(map(json.loads, (home / "events.jsonl").read_text().splitlines()))
    assert not any(e["phase"] == "dialog" for e in events)
    meta = verify_runner(home)
    while True:
        rc = invoke(["wsp.evaluate", name, "dialog", "--checkpoint", meta["model"]])
        after = tags(home / RESULT)
        assert before.items() <= after.items()
        print("origin", name, len(before), "->", len(after), "exit", rc, flush=True)
        if not rc:
            assert len(after) == 1376
            return True
        assert rc == 1
        failed(home)
        snapshot(name)
        if after == before:
            return False
        before = after


def next_stage(name):
    home = label(name)
    case = failed(home)
    root = WORK.parent / "failure_replay" / name
    observed = set(root.glob("*/failure.jsonl"))
    if (home / "pending.json").exists():
        meta = read(home / "pending.json")
        base = meta["origin"]
        number = len(meta["errors"]) + 1
    else:
        base, number = name, 1
    dest = f"{base}_queue{number}"
    assert not label(dest).exists()
    print(name, case, "isolated failure observation", flush=True)
    log = WORK.parent / f"observe-{name}-for-{number}.log"
    with log.open("x") as f:
        assert invoke(["wsp.observe_failure", name], stdout=f) == 1
    (report,) = set(root.glob("*/failure.jsonl")) - observed
    prepare(name, dest, report)
    return dest


def chain(name, more):
    for _ in range(more):
        stage = next_stage(name)
        folder = label(stage)
        logfile = WORK.parent / f"run-{stage}.log"
        before = parse(folder)
        print("running", stage, len(before), flush=True)
        with logfile.open("x") as f:
            rc = invoke(["wsp.deferred", "run", stage], stdout=f)
        current = parse(folder)
        print("staged", stage, len(current), "exit", rc, flush=True)
        if not rc:
            assert len(current) + len(read(folder / "pending.json")["errors"]) == 1376
            print("Complete staging. Validate using wsp.handoff", stage, flush=True)
            return
        assert (
            rc == 1
            and "RuntimeError: No progress in temporary queue."
            == logfile.read_text().strip().splitlines()[-1]
        )
        name = stage
    raise RuntimeError(f"Inspect stalled queue {name} before additional replays")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--more", type=int, default=8)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if a.fresh:
        assert a.name in ("base", "edited")
        if origin(a.name):
            sys.exit(0)
    else:
        assert (label(a.name) / "pending.json").exists()
    chain(a.name, a.more)
