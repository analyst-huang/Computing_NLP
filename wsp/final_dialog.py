"""Retry only original, verified, unfinished dialogue jobs after a handoff.

The unmodified runner can fail before it reaches all residual jobs in a
batch. A zero-progress failure is recorded as such. The script never
generates or scores a placeholder response or writes to a staged queue.
"""

import json
from argparse import ArgumentParser
from .continuity import snapshot, tags, check
from .deferred import label, read, RESULT, failed, verify_runner
from .recover import invoke


def run(name):
    assert name in ("base", "edited")
    home = label(name)
    assert not (home / "pending.json").exists()
    meta = verify_runner(home)
    receipts = list(map(json.loads, (home / "handoffs.jsonl").read_text().splitlines()))
    last = receipts[-1]
    stage = label(last["temporary_queue"])
    pending = set(last["pending"])
    assert pending and pending == set(read(stage / "pending.json")["errors"])
    before = tags(home / RESULT)
    assert len(before) + len(pending - before.keys()) == 1376
    report, _ = check(name)
    if report["complete"]:
        assert len(before) == 1376
        print("Final run had already completed.", flush=True)
        return
    failed(home)
    while True:
        snapshot(name)
        rc = invoke(["wsp.evaluate", name, "dialog", "--checkpoint", meta["model"]])
        after = tags(home / RESULT)
        assert before.items() <= after.items()
        assert after.keys() - before.keys() <= pending
        assert len(after) + len(pending - after.keys()) == 1376
        print(
            "Original launcher",
            name,
            len(before),
            "->",
            len(after),
            "exit",
            rc,
            flush=True,
        )
        if rc == 0:
            result, _ = check(name)
            assert result["complete"] and len(after) == 1376
            print(
                "All dialogue rows accounted for. Full preflight eligible.", flush=True
            )
            return
        assert rc == 1
        reason = failed(home)
        if after == before:
            snapshot(name)
            print(
                "No further records. Full scoring blocked.",
                reason,
                len(pending - after.keys()),
                flush=True,
            )
            raise SystemExit(2)
        before = after


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required.")
    p = ArgumentParser(description=__doc__)
    p.add_argument("name", choices=["base", "edited"])
    run(p.parse_args().name)
