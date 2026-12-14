"""Account for workers remaining after an origin retry failed.

This module cannot score or import results. If a worker succeeds in a
disposable window, the real launcher still has to generate its response
from scratch. A separate handoff and final retry remain mandatory.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from .covered import validate_origin
from .deferred import WORK, failed, label, parse, read, RESULT
from .evaluate import hash_file
from .recover import invoke
from .window import stage_many, is_independent
from .continuity import tags, digest


def verify_report(dest, pending, source):
    data = read(dest / "report.json")
    assert data["source"] == source.name and data["replies_exported"] == 0
    assert data["script_sha256"] == hash_file(source / "scripts/full_dialog.py")
    assert data["attempted"] == min(16, len(pending))
    reasons = {}
    for link in data["failed"]:
        path = dest / link["path"]
        assert (
            path.resolve().parent == dest.resolve()
            and hash_file(path) == link["sha256"]
        )
        (one,) = map(json.loads, path.read_text().splitlines())
        uid = one["id"]
        assert uid in pending and uid not in reasons and is_independent(uid)
        assert "result" not in one and "traceback" in one
        if one["exception"] == "KeyError":
            assert one["missing_arguments"] and one["traceback"][-1][:2] == [
                "qwen_fc.py",
                "_format_prompt",
            ]
        else:
            assert one["exception"] == "ValueError" and one["width"] >= 40960
            assert one["traceback"][-1][:2] == ["full_dialog.py", "decode"]
        reasons[uid] = one["exception"]
    assert len(reasons) <= data["attempted"]
    return dict(
        attempted=data["attempted"],
        failures=dict(Counter(reasons.values())),
        failed=len(reasons),
        discarded=data["attempted"] - len(reasons),
        replies_exported=0,
        proof=hash_file(dest / "report.json"),
    ), set(reasons)


def run(name, more):
    home = label(name)
    _, state = validate_origin(name)
    assert not state["complete"]
    initial = tags(home / RESULT)
    receipts = state["resumed_work"]
    rnd = len(receipts)
    remaining = set(receipts[-1]["pending"]) - initial.keys()
    assert len(remaining) + len(initial) == 1376 and all(map(is_independent, remaining))
    out = WORK.parent / "failure_replay" / name
    summary = dict(
        origin=name,
        round=rnd,
        prior=digest(initial),
        outstanding=len(remaining),
        observations=[],
    )
    ix = len(list(out.glob("residuals-*.json")))
    where = out / f"residuals-{ix}.json"
    assert not where.exists()
    src = home
    for i in range(more):
        cause = failed(src)
        prior = parse(src)
        already = set(read(src / "pending.json")["errors"]) if src != home else set()
        pending = remaining - prior.keys() - already
        assert len(pending) + len(prior) + len(already) == 1376 and pending
        folder = WORK.parent / "failure_replay" / src.name
        before = set(folder.glob("*-window/report.json"))
        log = WORK.parent / f"residuals-{name}-{ix}-{i}.log"
        print("Unscored recheck", src.name, len(pending), flush=True)
        with log.open("x") as f:
            rc = invoke(["wsp.window", src.name], stdout=f)
        assert rc == 0, str(log)
        (report,) = set(folder.glob("*-window/report.json")) - before
        info, errors = verify_report(report.parent, pending, src)
        assert parse(src) == prior and parse(report.parent) == prior
        summary["observations"].append(info)
        print(info, flush=True)
        if errors == pending and len(prior) == len(initial):
            summary["status"] = (
                "every residual worker raised an exception in the disposable replay"
            )
            break
        if cause not in info["failures"]:
            summary["status"] = (
                "exception type did not recur in the window, retry origin"
            )
            break
        stage = stage_many(src.name, report.parent, round_number=rnd)
        src = label(stage)
        assert set(read(src / "pending.json")["errors"]) == already | errors
        output = WORK.parent / f"run-{stage}.log"
        with output.open("x") as f:
            rc = invoke(["wsp.deferred", "run", stage], stdout=f)
        after = parse(src)
        assert (
            prior.keys() <= after.keys()
            and after.keys() - prior.keys() <= pending - errors
        )
        info.update(queue=stage, new_from_original=len(after) - len(prior), rc=rc)
        if rc == 0:
            assert len(after) + len(already | errors) == 1376
            summary["status"] = "check handoff and retry origin"
            summary["queue"] = stage
            print(
                stage,
                len(after) - len(initial),
                "additional records for handoff",
                flush=True,
            )
            break
        assert rc == 1 and output.read_text().strip().endswith(
            "RuntimeError: No progress in temporary queue."
        )
    else:
        raise RuntimeError(f"Review residual queue {src.name}")
    assert tags(home / RESULT) == initial
    print(summary["status"], flush=True)
    with where.open("x") as f:
        json.dump(summary, f, indent=2)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--more", type=int, default=16)
    a = ap.parse_args()
    assert 1 <= a.more <= 64
    run(a.name, a.more)
