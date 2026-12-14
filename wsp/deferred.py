"""Work on other dialogues after an actual formatter or overflow exception stalls resumption.

An isolated temporary mirror can use the *observed* exception as a record of
an attempted ID in BFCL's resume ledger. This record has a traceback and no
response. It can never be scored. Only independent multi-turn tasks can be
deferred. Memory prerequisites and descendants are never bypassed.

The original workspace, checkpoints, inputs, benchmark scripts and official
scorer are unchanged. Only complete rows produced by the verified original
dialogue script can be brought back. The deferred item must run again in
the original mirror before full coverage can pass.
"""

from argparse import ArgumentParser
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import shutil
import sys
import subprocess

from .continuity import tags, digest, snapshot
from .evaluate import WORK, ROOT, LOCK, check_locked, setup, hash_file

RESULT = Path("outputs/full/result")
MODEL = "Qwen_Qwen3-1.7B-FC"


def read(p):
    return json.loads(p.read_text())


def label(name):
    if not name.replace("_", "").replace("-", "").isalnum():
        raise ValueError(name)
    return WORK / name


def verify_runner(home):
    check_locked(home, "dialog")
    info = read(home / "evidence.json")
    for name, expected in info["scripts"].items():
        assert hash_file(home / "scripts" / (name + ".py")) == expected
    assert Path(info["model"]) == (home / "models/Qwen3-1.7B").resolve()
    return info


def failed(home):
    events = [
        json.loads(line) for line in (home / "events.jsonl").read_text().splitlines()
    ]
    dialog = [e for e in events if e["phase"] == "dialog"]
    assert dialog and dialog[-1]["returncode"] != 0
    last = (
        (home / "logs/dialog.log").read_text(errors="replace").strip().splitlines()[-1]
    )
    if last == "KeyError: 'arguments'":
        return "KeyError"
    value = re.fullmatch(r"ValueError: Context overflow (\d+)", last)
    if value and int(value.group(1)) >= 40960:
        return "ValueError"
    raise RuntimeError("This exception is not eligible for a temporary queue")


def parse(home):
    # No error record may ever carry model output, and vice versa.
    expected = (
        read(home / "pending.json")["errors"]
        if (home / "pending.json").exists()
        else {}
    )
    seen = set()
    output = {}
    for p in sorted((home / RESULT).rglob("*_result.json")):
        if not p.name.startswith(("BFCL_v4_multi_turn_", "BFCL_v4_memory_")):
            continue
        for line in p.read_bytes().splitlines(keepends=True):
            if not line.strip():
                continue
            value = json.loads(line)
            k = value["id"]
            assert k not in output and k not in seen
            if "traceback" in value:
                assert k in expected and value == expected[k] and "result" not in value
                seen.add(k)
            else:
                assert k not in expected and isinstance(value["result"], list)
                output[k] = (p.relative_to(home / RESULT), line)
    assert set(expected) == seen
    return output


def prepare(source, stage, exception):
    old = label(source)
    dest = label(stage)
    cause = failed(old)
    meta = verify_runner(old)
    if dest.exists():
        raise FileExistsError(dest)
    directory = (WORK.parent / "failure_replay" / source).resolve()
    if not exception.resolve(strict=True).is_relative_to(directory):
        raise ValueError(
            "Provide the original exception sidecar from the separate replay"
        )
    (err,) = list(map(json.loads, exception.read_text().splitlines()))
    assert err["exception"] == cause
    if cause == "KeyError":
        assert err["missing_arguments"] and err["traceback"][-1][:2] == [
            "qwen_fc.py",
            "_format_prompt",
        ]
    else:
        assert cause == "ValueError" and err["width"] >= 40960
        assert err["traceback"][-1][:2] == ["full_dialog.py", "decode"]
    k = err["id"]
    if not re.fullmatch(r"multi_turn_(base|miss_func|miss_param|long_context)_\d+", k):
        raise ValueError("Only standalone multi-turn failures can be deferred")
    real = parse(old)
    assert k not in real
    previous = (
        read(old / "pending.json")
        if (old / "pending.json").exists()
        else dict(origin=source, errors={})
    )
    assert k not in previous["errors"]
    skipped = {**previous["errors"], k: err}
    snapshot_home = label(previous["origin"])
    if old == snapshot_home:
        snapshot(source)
    assert verify_runner(snapshot_home) == meta
    prior = tags(snapshot_home / RESULT)
    assert prior.keys() <= real.keys()
    setup(stage, Path(meta["model"]))
    assert verify_runner(dest) == meta
    shutil.copytree(old / RESULT, dest / RESULT)
    for rel in ("outputs/full/run_config.json", "outputs/full/single_ids.json"):
        shutil.copyfile(old / rel, dest / rel)
    tracking = dict(
        origin=previous["origin"],
        source=source,
        errors=skipped,
        prior_count=len(prior),
        prior_sha256=digest(prior),
        rows_at_start=len(real),
        exception_sha256=hash_file(exception),
        time=datetime.now(timezone.utc).isoformat(),
    )
    (dest / "pending.json").write_text(json.dumps(tracking, indent=2) + "\n")
    category = k.rsplit("_", 1)[0]
    file = dest / RESULT / MODEL / "multi_turn" / f"BFCL_v4_{category}_result.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    # The scheduler reads the ID to defer. score_full.py rejects every traceback.
    with file.open("ab") as f:
        f.write(exception.read_bytes())
    assert parse(dest) == real
    print(
        "Temporary queue",
        stage,
        "completed records",
        len(real),
        "unresolved exceptions",
        len(skipped),
        flush=True,
    )


def run(stage):
    home = label(stage)
    meta = verify_runner(home)
    assert (home / "pending.json").is_file()
    while True:
        before = parse(home)
        cmd = [
            sys.executable,
            "-m",
            "wsp.evaluate",
            stage,
            "dialog",
            "--checkpoint",
            meta["model"],
        ]
        status = subprocess.run(cmd, cwd=ROOT)
        after = parse(home)
        assert before.keys() <= after.keys()
        for key in before:
            assert json.loads(before[key][1]) == json.loads(after[key][1])
        print(
            stage, len(before), "->", len(after), "exit", status.returncode, flush=True
        )
        if not status.returncode:
            assert len(after) + len(read(home / "pending.json")["errors"]) == 1376
            return
        failed(home)
        if len(before) >= len(after):
            raise RuntimeError("No progress in temporary queue.")


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="phase", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("source")
    q.add_argument("stage")
    q.add_argument("exception", type=Path)
    q = sub.add_parser("run")
    q.add_argument("stage")
    opt = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if opt.phase == "prepare":
        prepare(opt.source, opt.stage, opt.exception)
    if opt.phase == "run":
        run(opt.stage)
