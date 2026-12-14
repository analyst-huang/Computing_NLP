"""Log the ID and type of a formatter error or overflow in an isolated replay.

No data arguments, input strings, model responses or answers are logged.
This is a diagnostic replay, never a source of scored model responses.
Every original program file and model input is copied or linked by identity.
A standard Python thread tracer records the failing exception and lets it
propagate. There is no change to any inference method or return value.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import runpy
import shutil
import sys
import threading
import traceback

from .evaluate import WORK, LOCK, ROOT, hash_file, check_locked
from .continuity import tags


def watch(filename):
    def event(frame, operation, arg):
        if operation != "exception":
            return event
        kind, value, trace = arg
        if kind is not KeyError:
            return event
        chain = []
        while trace is not None:
            code = trace.tb_frame.f_code
            chain.append([Path(code.co_filename).name, code.co_name, trace.tb_lineno])
            trace = trace.tb_next
        if chain[-1][:2] != ["qwen_fc.py", "_format_prompt"]:
            return event
        d = frame.f_locals
        record = dict(
            id=d["test_entry_id"],
            turn=d["turn_idx"],
            step=d["count"],
            exception=kind.__name__,
            missing_arguments=(value.args == ("arguments",)),
            traceback=chain,
        )
        with filename.open("a") as fp:
            fp.write(json.dumps(record) + "\n")
            fp.flush()
        return event

    def dispatch(frame, operation, arg):
        code = frame.f_code
        if (
            code.co_name == "inference_multi_turn_prompting"
            and code.co_filename.endswith("/base_handler.py")
        ):
            frame.f_trace_lines = False
            return event

    return dispatch


def observe_overflow(filename):
    """Record an uncaught decode failure at the original runner's logger.

    Inspect only the failed Future's identity and the waiting worker's ID.
    This is installed exclusively in a disposable replay, after loading the
    original scripts by hash. It does not touch generation or catch the error.
    """
    old = traceback.print_exc

    def log(*args, **kwargs):
        exc, failure, tb = sys.exc_info()
        try:
            if exc is ValueError and str(failure).startswith("Context overflow "):
                frames = []
                while tb is not None:
                    code = tb.tb_frame.f_code
                    frames.append(
                        [Path(code.co_filename).name, code.co_name, tb.tb_lineno]
                    )
                    last = tb.tb_frame
                    tb = tb.tb_next
                if frames[-1][:2] != ["full_dialog.py", "decode"]:
                    return
                width = int(last.f_locals["width"])
                assert width > 0 and width == int(str(failure).split()[-1])
                failed = {id(pair[1]) for pair in last.f_locals["batch"]}
                found = []
                for f in sys._current_frames().values():
                    matched = False
                    while f is not None:
                        if (
                            f.f_code.co_name == "query"
                            and f.f_code.co_filename.endswith("/full_dialog.py")
                        ):
                            matched = id(f.f_locals.get("future")) in failed
                        if (
                            matched
                            and f.f_code.co_name == "inference_multi_turn_prompting"
                        ):
                            if not f.f_code.co_filename.endswith("/base_handler.py"):
                                break
                            local = f.f_locals
                            found.append(
                                dict(
                                    id=local["test_entry_id"],
                                    turn=local["turn_idx"],
                                    step=local["count"],
                                    exception="ValueError",
                                    width=width,
                                    traceback=frames,
                                )
                            )
                            break
                        f = f.f_back
                assert len(found) == len(failed) == 1
                with filename.open("a") as fp:
                    fp.write(json.dumps(found[0]) + "\n")
        finally:
            old(*args, **kwargs)

    traceback.print_exc = log


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("name")
    args = ap.parse_args()
    if not args.name.replace("_", "").replace("-", "").isalnum():
        raise ValueError("Invalid label")
    source = WORK / args.name
    check_locked(source, "dialog")
    lock = json.loads(LOCK.read_text())
    root = WORK.parent / "failure_replay" / args.name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = root / stamp
    for folder in ("scripts", "models", "outputs/full"):
        (dest / folder).mkdir(exist_ok=False, parents=True)
    for entry in ("config", "models/Qwen3-1.7B", "third_party"):
        (dest / entry).symlink_to(
            (source / entry).resolve(strict=True), target_is_directory=True
        )
    for stem, digest in lock["scripts"].items():
        name = f"scripts/{stem}.py"
        shutil.copyfile(source / name, dest / name)
        assert hash_file(dest / name) == digest
    evidence = json.loads((source / "evidence.json").read_text())
    for key, digest in evidence["sha256"].items():
        assert hash_file(dest / "models/Qwen3-1.7B" / key) == digest
    # Work entirely on the copied checkpoint of the interrupted process.
    sub = "outputs/full/result"
    shutil.copytree(source / sub, dest / sub)
    if (source / "pending.json").is_file():
        from .deferred import parse as compare

        shutil.copyfile(source / "pending.json", dest / "pending.json")
    else:

        def compare(location):
            return tags(location / sub)

    prior = compare(dest)
    if prior != compare(source):
        raise RuntimeError("Run only after the source process has exited")
    script = dest / "scripts/full_dialog.py"
    print(
        "Isolated run",
        dest,
        "preserved",
        len(prior),
        "complete dialogue cases",
        flush=True,
    )
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
        BFCL_PROJECT_ROOT=str(dest / "outputs/full"),
    )
    os.chdir(dest)
    sys.path.insert(0, str(script.parent))
    sys.argv = [str(script)]
    observe_overflow(dest / "failure.jsonl")
    threading.settrace(watch(dest / "failure.jsonl"))
    runpy.run_path(str(script), run_name="__main__")


if __name__ == "__main__":
    main()
