"""Isolate multiple exceptions at a stalled checkpoint, exclusively for scheduling.

This is a disposable, UN-SCORABLE diagnostic. Start the first eligible window
of at most 16 independent multi-turn workers on a copy. Use the original
handler, query and decode with no replacement of a response or prompt. The
failed future gets its own actual exception. Unlike the scoring run, other
workers can finish, and no new worker is admitted. Drop all replies, even
successful ones. Keep only the IDs and provenance of errors. This allows
a whole cluster of failures to be put aside before retrying the original
script for the remaining calls. ALL affected IDs still have to be run by
the unmodified script. Never score a temporary queue.
"""

from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from queue import Empty
import re
import runpy
import shutil
import sys
from .deferred import label, failed, parse, verify_runner, RESULT, MODEL, read, prepare
from .evaluate import WORK, LOCK, hash_file


def is_independent(key):
    return bool(
        re.fullmatch(r"multi_turn_(base|miss_func|miss_param|long_context)_\d+", key)
    )


def isolate(source):
    name = source.name
    meta = verify_runner(source)
    cause = failed(source)
    root = WORK.parent / "failure_replay" / name
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dest = root / (stamp + "-window")
    for sub in ("scripts", "models", "outputs/full"):
        (dest / sub).mkdir(exist_ok=False, parents=True)
    for rel in ("config", "models/Qwen3-1.7B", "third_party"):
        (dest / rel).symlink_to(
            (source / rel).resolve(strict=True), target_is_directory=True
        )
    for stem, digest in read(LOCK)["scripts"].items():
        rel = f"scripts/{stem}.py"
        shutil.copyfile(source / rel, dest / rel)
        assert hash_file(dest / rel) == digest
    for key, digest in meta["sha256"].items():
        assert hash_file(dest / "models/Qwen3-1.7B" / key) == digest
    shutil.copytree(source / RESULT, dest / RESULT)
    if (source / "pending.json").exists():
        shutil.copyfile(source / "pending.json", dest / "pending.json")
    prior = parse(source)
    assert prior == parse(dest)
    print("Stalled", name, cause, len(prior), "unscored diagnostic", dest, flush=True)
    return dest


def overflow(error):
    tb = error.__traceback__
    while tb.tb_next:
        tb = tb.tb_next
    code = tb.tb_frame.f_code
    if (Path(code.co_filename).name, code.co_name) != ("full_dialog.py", "decode"):
        raise error
    local = tb.tb_frame.f_locals
    width = int(local["width"])
    assert width >= 40960 and str(error) == f"Context overflow {width}"
    ((_, future),) = local["batch"]
    return future, width


def report(exc, key):
    assert is_independent(key)
    tb = exc.__traceback__
    frames = []
    loc = None
    while tb is not None:
        code = tb.tb_frame.f_code
        frames.append([Path(code.co_filename).name, code.co_name, tb.tb_lineno])
        if frames[-1][:2] == ["base_handler.py", "inference_multi_turn_prompting"]:
            loc = tb.tb_frame.f_locals
        tb = tb.tb_next
    if loc is None or loc["test_entry_id"] != key:
        raise exc
    rec = dict(
        id=key,
        turn=loc["turn_idx"],
        step=loc["count"],
        exception=type(exc).__name__,
        traceback=frames,
    )
    if type(exc) is KeyError:
        if frames[-1][:2] != ["qwen_fc.py", "_format_prompt"] or exc.args != (
            "arguments",
        ):
            raise exc
        rec["missing_arguments"] = True
    elif type(exc) is ValueError:
        _, rec["width"] = overflow(exc)
    else:
        raise exc
    return rec


def finish_batch(decode, batch):
    # decode may have recursively completed a prefix before reaching the
    # single failing request. Never call those completed futures again.
    while batch:
        try:
            decode(batch)
            assert all(f.done() for _, f in batch)
            return
        except ValueError as e:
            f, _ = overflow(e)
            assert not f.done() and sum(b is f for _, b in batch) == 1
            f.set_exception(e)
            batch = [item for item in batch if not item[1].done()]


def run(dest, source):
    os.environ.update(
        BFCL_PROJECT_ROOT=str(dest / "outputs/full"),
        HF_HUB_OFFLINE="1",
        TOKENIZERS_PARALLELISM="false",
    )
    os.chdir(dest)
    sys.path.insert(0, str(dest / "scripts"))
    script = dest / "scripts/full_dialog.py"
    ns = runpy.run_path(str(script), run_name="isolated_diagnosis")
    env = ns["query"].__globals__
    assert ns["decode"].__wrapped__.__globals__ is env
    env["tokenizer"] = ns["AutoTokenizer"].from_pretrained(
        ns["MODEL_DIR"], local_files_only=True, padding_side="left"
    )
    env["model"] = (
        ns["AutoModelForCausalLM"]
        .from_pretrained(
            ns["MODEL_DIR"],
            local_files_only=True,
            dtype=ns["torch"].bfloat16,
            device_map="cuda",
        )
        .eval()
    )
    args = ns["NS"](
        result_dir=ns["OUTPUT"] / "result", allow_overwrite=False, run_ids=False
    )
    cats, entries = ns["get_involved_test_entries"](
        ns["MEMORY_CATEGORY"] + ns["MULTI_TURN_CATEGORY"], False
    )
    cases = ns["collect_test_cases"](args, ns["MODEL"] + "-FC", cats, entries)
    todo = {e["id"]: e for e in cases}
    ready = []
    for key, entry in todo.items():
        if len(ready) == 16:
            break
        if any(d in todo for d in entry.get("depends_on", [])):
            continue
        if not is_independent(key):
            break
        ready.append(key)
    assert ready
    failures = []
    with ThreadPoolExecutor(max_workers=16) as pool:
        active = {
            pool.submit(ns["handler"].inference, todo[key], False, True): key
            for key in ready
        }
        try:
            while active:
                batch = []
                try:
                    while len(batch) < min(16, len(active)):
                        batch.append(ns["pending"].get(timeout=0.015))
                except Empty:
                    pass
                finish_batch(ns["decode"], batch)
                for future in list(active):
                    if future.done():
                        key = active.pop(future)
                        exc = future.exception()
                        if exc is not None:
                            r = report(exc, key)
                            sidecar = dest / f"exception-{len(failures):02d}.jsonl"
                            sidecar.write_text(json.dumps(r) + "\n")
                            failures.append(
                                dict(path=sidecar.name, sha256=hash_file(sidecar))
                            )
                            print(
                                "observed",
                                r["exception"],
                                "count",
                                len(failures),
                                flush=True,
                            )
        except BaseException:
            import traceback

            traceback.print_exc()
            os._exit(1)
    assert parse(source) == parse(dest)
    assert ns["pending"].empty()
    info = dict(
        source=source.name,
        attempted=len(ready),
        failed=failures,
        replies_exported=0,
        script_sha256=hash_file(script),
    )
    (dest / "report.json").write_text(json.dumps(info, indent=2) + "\n")
    print(
        "Discarded all responses. Observed",
        len(failures),
        "exceptions in",
        len(ready),
        "independent attempts.",
        flush=True,
    )


def stage_many(name, dest, *, round_number=0):
    src = label(name)
    cause = failed(src)
    assert (
        dest.resolve(strict=True).parent
        == (WORK.parent / "failure_replay" / name).resolve()
    )
    report = read(dest / "report.json")
    assert report["source"] == name and report["replies_exported"] == 0
    assert report["script_sha256"] == hash_file(src / "scripts/full_dialog.py")
    assert 0 < len(report["failed"]) <= report["attempted"] <= 16
    prior = parse(src)
    assert prior == parse(dest)
    old = (
        read(src / "pending.json")
        if (src / "pending.json").is_file()
        else dict(origin=name, errors={})
    )
    new = {}
    for link in report["failed"]:
        path = dest / link["path"]
        assert (
            path.resolve().parent == dest.resolve()
            and hash_file(path) == link["sha256"]
        )
        (r,) = list(map(json.loads, path.read_text().splitlines()))
        key = r["id"]
        assert (
            is_independent(key)
            and key not in old["errors"]
            and key not in prior
            and key not in new
        )
        assert "result" not in r and "traceback" in r
        if r["exception"] == "ValueError":
            assert r["width"] >= 40960 and r["traceback"][-1][:2] == [
                "full_dialog.py",
                "decode",
            ]
        else:
            assert r["exception"] == "KeyError" and r["missing_arguments"]
            assert r["traceback"][-1][:2] == ["qwen_fc.py", "_format_prompt"]
        new[key] = (r, path)
    first = next(k for k, (r, _) in new.items() if r["exception"] == cause)
    # A second handoff can observe fewer residual errors than the first.
    # Preserve the earlier folders. Each round has room for all 800
    # independent jobs. This never changes the runner or the result files.
    assert type(round_number) is int and round_number >= 0
    count = len(old["errors"]) + len(new)
    assert 0 < count <= 800
    stage = f"{old['origin']}_queue{round_number*1000+count}"
    prepare(name, stage, new[first][1])
    home = label(stage)
    pending = read(home / "pending.json")
    pending["window_sha256"] = hash_file(dest / "report.json")
    pending["window"] = {k: hash_file(p) for k, (_, p) in new.items()}
    for k, (r, p) in new.items():
        if k == first:
            continue
        category = k.rsplit("_", 1)[0]
        target = (
            home / RESULT / MODEL / "multi_turn" / f"BFCL_v4_{category}_result.json"
        )
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("ab") as fp:
            fp.write(p.read_bytes())
        pending["errors"][k] = r
    (home / "pending.json").write_text(json.dumps(pending, indent=2) + "\n")
    assert parse(home) == prior
    print(
        "Temporary queue",
        stage,
        "total exceptions pending",
        len(pending["errors"]),
        flush=True,
    )
    return stage


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("name")
    a = parser.parse_args()
    source = label(a.name)
    run(isolate(source), source)
