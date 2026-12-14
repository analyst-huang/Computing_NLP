"""Advance a stalled queue using the separate diagnostic, then the real script.

Use a disposable window only to recover independent exception identities
when the original launcher has stopped making progress. NEVER run a scorer
or import any diagnostic model output. The original five scripts are sealed.
"""

from argparse import ArgumentParser
from .window import stage_many
from .recover import invoke, origin
from .deferred import WORK, failed, label, parse


def observe(name):
    failed(label(name))
    root = WORK.parent / "failure_replay" / name
    prior = set(root.glob("*-window/report.json"))
    out = WORK.parent / f"window-{name}-{len(prior)}.log"
    print("Independent diagnostic", name, flush=True)
    with out.open("x") as f:
        rc = invoke(["wsp.window", name], stdout=f)
    assert not rc, (rc, str(out))
    (report,) = set(root.glob("*-window/report.json")) - prior
    return stage_many(name, report.parent)


def chain(name, more):
    for _ in range(more):
        stage = observe(name)
        folder = label(stage)
        logfile = WORK.parent / f"run-{stage}.log"
        before = parse(folder)
        print("running", stage, len(before), flush=True)
        with logfile.open("x") as f:
            rc = invoke(["wsp.deferred", "run", stage], stdout=f)
        current = parse(folder)
        print("staged", stage, len(current), "exit", rc, flush=True)
        if not rc:
            print("Complete staging. Validate using wsp.handoff", stage, flush=True)
            return
        assert (
            rc == 1
            and logfile.read_text().strip().splitlines()[-1]
            == "RuntimeError: No progress in temporary queue."
        )
        name = stage
    raise RuntimeError(f"Inspect stalled queue {name} before additional replays")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ap = ArgumentParser(description=__doc__)
    ap.add_argument("name")
    ap.add_argument("--fresh", action="store_true")
    ap.add_argument("--more", type=int, default=10)
    p = ap.parse_args()
    if p.fresh:
        assert p.name in ("base", "edited")
        if origin(p.name):
            raise SystemExit(0)
    chain(p.name, p.more)
