"""Resume a temporary mirror when memory activity masks a multi-turn stall.

This post-lock utility only schedules original launcher invocations and
existing isolated failure observation. Never handle a pending memory
example as a standalone job. Never generate, edit, score or invent a row.
When the driver stops, validate the final mirror via wsp.handoff.
"""

from argparse import ArgumentParser
from collections import Counter
import json
from .completion import events, done as verified_done
from .deferred import failed, label, parse, read, verify_runner
from .recover import invoke, next_stage


def progress(log):
    parts = log.split("Traceback (most recent call last):")
    done = []
    for block in parts[:-1]:
        keys = events(block)
        groups = Counter()
        for _, _, k in keys:
            if k.startswith("multi_turn_"):
                groups["independent"] += 1
            elif k.startswith("memory_"):
                groups["memory"] += 1
            else:
                raise ValueError("Unexpected completion identifier")
        done.append((groups["independent"], groups["memory"]))
    assert "DONE" not in parts[-1]
    return done


def stalled(done):
    if not done:
        return False
    return done[-1] == (0, 0) or len(done) > 1 and not any(a for a, b in done[-2:])


def existing(home):
    log = home / "logs/dialog.log"
    events = home / "events.jsonl"
    if not events.exists():
        assert (
            not log.exists()
            and len(parse(home)) == read(home / "pending.json")["rows_at_start"]
        )
        return []
    data = list(map(json.loads, events.read_text().splitlines()))
    assert data and all(v["phase"] == "dialog" and v["returncode"] == 1 for v in data)
    cause = failed(home)
    text = log.read_text(errors="replace")
    done = progress(text)
    assert {k for _, _, k in verified_done(text)} <= parse(home).keys()
    assert len(data) == len(done)
    assert sum(a + b for a, b in done) + read(home / "pending.json")[
        "rows_at_start"
    ] == len(parse(home))
    print(home.name, "standalone / memory counts", done, "last", cause, flush=True)
    return done


def drive(queue, more):
    count = 0
    while True:
        home = label(queue)
        pending = read(home / "pending.json")
        meta = verify_runner(home)
        prior = parse(home)
        if stalled(existing(home)):
            if count >= more:
                raise RuntimeError(
                    f"Review stalled queue {queue} before further isolated replays"
                )
            queue = next_stage(queue)
            count += 1
            continue
        print(queue, len(prior), "verified original launch", flush=True)
        rc = invoke(["wsp.evaluate", queue, "dialog", "--checkpoint", meta["model"]])
        after = parse(home)
        assert prior.keys() <= after.keys()
        assert all(
            json.loads(after[k][1]) == json.loads(v[1]) for k, v in prior.items()
        )
        if rc == 0:
            assert len(after) + len(pending["errors"]) == 1376
            print("Validate using wsp.handoff", queue, len(after), flush=True)
            return
        assert rc == 1
        failed(home)


if __name__ == "__main__":
    a = ArgumentParser()
    a.add_argument("queue")
    a.add_argument("--more", type=int, default=2)
    a.add_argument("--check", action="store_true")
    args = a.parse_args()
    if not __debug__:
        raise RuntimeError("Assertions required")
    assert 0 <= args.more <= 64
    if args.check:
        home = label(args.queue)
        assert (home / "pending.json").is_file()
        verify_runner(home)
        print("Stalled", stalled(existing(home)))
    else:
        drive(args.queue, args.more)
