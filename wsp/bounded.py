"""Original launcher with bounded retries for a recurring failure.

Use the existing diagnostics solely for scheduling. Never change a model
call or import a response from a diagnostic. No access to a score. A
completed temporary run must still go through handoff and origin retry.
"""

from argparse import ArgumentParser
from .continuity import snapshot
from .deferred import verify_runner, failed, label, parse, read
from .mixed import existing, progress, stalled
from .recover import invoke
from .window_chain import observe
import json


def ready(done):
    # Avoid running the same stalled group until all independent work
    # elsewhere has finished. One window is 16 original workers.
    return stalled(done) or (
        len(done) >= 2 and all(independent < 16 for independent, _ in done[-2:])
    )


def origin_history(home):
    assert not (home / "handoffs.jsonl").exists()
    events = [
        json.loads(line) for line in (home / "events.jsonl").read_text().splitlines()
    ]
    attempts = [e for e in events if e["phase"] == "dialog"]
    if not attempts:
        assert not parse(home)
        return []
    assert all(e["returncode"] == 1 for e in attempts)
    failed(home)
    done = progress((home / "logs/dialog.log").read_text(errors="replace"))
    assert len(attempts) == len(done) and sum(a + b for a, b in done) == len(
        parse(home)
    )
    return done


def drive(name, more):
    used = 0
    while True:
        home = label(name)
        meta = verify_runner(home)
        prior = parse(home)
        origin = not (home / "pending.json").exists()
        if origin:
            assert name in ("base", "edited")
            done = origin_history(home)
        else:
            done = existing(home)
        if ready(done):
            if used >= more:
                raise RuntimeError(
                    f"Review stalled queue {name} before further diagnostics"
                )
            # Requires a fresh, matching, eligible exception in the disposable replay.
            name = observe(name)
            used += 1
            continue
        print("Running", name, len(prior), flush=True)
        rc = invoke(["wsp.evaluate", name, "dialog", "--checkpoint", meta["model"]])
        after = parse(home)
        assert prior.keys() <= after.keys()
        assert all(
            json.loads(after[k][1]) == json.loads(v[1]) for k, v in prior.items()
        )
        print("Prior and current", name, len(prior), len(after), "exit", rc, flush=True)
        if rc == 0:
            if origin:
                assert len(after) == 1376
                print("Complete original launcher", name, flush=True)
            else:
                assert len(after) + len(read(home / "pending.json")["errors"]) == 1376
                print("Validate with wsp.handoff", name, flush=True)
            return
        assert rc == 1
        failed(home)
        if origin:
            snapshot(name)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--more", type=int, default=8)
    args = ap.parse_args()
    assert 0 <= args.more <= 64
    drive(args.name, args.more)
