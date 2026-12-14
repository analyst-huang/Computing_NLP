"""Resume an interrupted dialogue job using the original runner's skip logic.

The only supported exception for unattended recovery is a missing field
in the Qwen history formatter. Never repair, add, drop or rescore a row.
Do not repeat any completed run. Stop if an attempt produces no new rows.
"""

from argparse import ArgumentParser
import json
import os
from pathlib import Path
import subprocess
import sys

from .continuity import snapshot, tags
from .evaluate import ROOT, WORK


def inspect(name):
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(name)
    home = WORK / name
    trace = (home / "logs/dialog.log").read_text(errors="replace")
    calls = [json.loads(r) for r in (home / "events.jsonl").read_text().splitlines()]
    dialogs = [r for r in calls if r["phase"] == "dialog"]
    if not dialogs or dialogs[-1]["returncode"] == 0:
        raise ValueError("Only resume a failed dialogue job.")
    last = trace.split("Traceback (most recent call last):")[-1]
    if (
        'qwen_fc.py"' not in last
        or "_format_prompt" not in last
        or not last.strip().endswith("KeyError: 'arguments'")
    ):
        raise RuntimeError("Inspect the cause of the failure before proceeding.")
    return tags(home / "outputs/full/result")


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("name")
    args = p.parse_args()
    home = WORK / args.name
    rows = inspect(args.name)
    model = Path(json.loads((home / "evidence.json").read_text())["model"])
    # Only change console flushing, so the last step counters survive os._exit.
    env = dict(os.environ, PYTHONUNBUFFERED="1")
    while True:
        snapshot(args.name)
        cmd = [
            sys.executable,
            "-m",
            "wsp.evaluate",
            args.name,
            "dialog",
            "--checkpoint",
            str(model),
        ]
        status = subprocess.run(cmd, cwd=ROOT, env=env)
        now = tags(home / "outputs/full/result")
        if not rows.items() <= now.items():
            raise RuntimeError("Previously completed rows changed")
        print(
            args.name, "progress", len(rows), len(now), "return code", status.returncode, flush=True
        )
        if status.returncode == 0:
            break
        if len(now) <= len(rows):
            raise RuntimeError("No further progress. Inspect the failure.")
        rows = inspect(args.name)


if __name__ == "__main__":
    main()
