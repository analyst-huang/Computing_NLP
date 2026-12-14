"""Isolate dialogue recovery for the MI candidate.

The five protocol scripts and launcher are always verified byte copies.
Only origin-name allowlists in the copied *post-study recovery tools*
differ. In the new mirror, writes may only target 'mi' or its own queues.
This module cannot construct weights or touch the handoff of an earlier run.
"""

import argparse, json, re
from .bfcl import (
    E,
    WRK,
    OUT,
    OLD,
    MODEL,
    prepare,
    identical,
    invoke,
    hash_file,
)

LIBRARY = (
    "continuity",
    "completion",
    "deferred",
    "recover",
    "window",
    "window_chain",
    "handoff",
    "observe_failure",
    "final_dialog",
    "covered",
    "mixed",
    "residuals",
    "bounded",
)
LABELS = {
    "bounded": [('assert name in ("base", "edited")', 'assert name == "mi"')],
    "recover": [('assert a.name in ("base", "edited")', 'assert a.name == "mi"')],
    "window_chain": [('assert p.name in ("base", "edited")', 'assert p.name == "mi"')],
    "final_dialog": [
        ('assert name in ("base", "edited")', 'assert name == "mi"'),
        ('choices=["base", "edited"]', 'choices=["mi"]'),
    ],
    "covered": [
        ('assert name in ("base", "edited")', 'assert name == "mi"'),
        ('choices=("base", "edited")', 'choices=("mi",)'),
        (
            'assert a.names in (["base"], ["edited"], ["base", "edited"])',
            'assert a.names == ["mi"]',
        ),
    ],
}


def install(dst):
    record = {}
    for mod in LIBRARY:
        a = OLD / (mod + ".py")
        b = dst / "wsp" / a.name
        b.parent.mkdir(parents=True, exist_ok=True)
        x = a.read_bytes()
        for old, new in LABELS.get(mod, ()):
            assert x.count(old.encode()) == 1
            x = x.replace(old.encode(), new.encode())
        compile(x, str(b), "exec")
        if not b.exists():
            b.write_bytes(x)
        assert b.read_bytes() == x and b.resolve() == b
        record[mod] = dict(
            source=hash_file(a), mirror=hash_file(b), allowlist_only=mod in LABELS
        )
        assert (record[mod]["source"] != record[mod]["mirror"]) == (mod in LABELS)
    return record


def ready():
    state, cfg = prepare()
    assert "dialog" in cfg["scope"] == state["models"]["mi"]["scope"]
    assert all(
        state["prior"]["wsp/" + name + ".py"] == hash_file(OLD / (name + ".py"))
        for name in LIBRARY
    )
    root = WRK / "wsp/work/bench/mi"
    assert root.resolve(strict=True) == root
    single = (E / "bfcl-events.jsonl").read_bytes()
    assert (root / "events.jsonl").read_bytes().startswith(single)
    ok = {
        r["phase"] for r in map(json.loads, single.splitlines()) if not r["returncode"]
    }
    assert ok == {"single", "subset", "score-single", "score-subset"}
    info = json.loads((root / "evidence.json").read_text())
    assert info["sha256"] == state["models"]["mi"]["sha256"]
    assert info["scripts"] == state["scripts"]
    assert (root / "models/Qwen3-1.7B").resolve() == MODEL
    assert not (root / "pending.json").exists()
    record = install(WRK)
    temp = E / "bfcl-dialog-layout.json"
    if not temp.exists():
        temp.write_text(json.dumps(record, indent=2) + "\n")
    assert json.loads(temp.read_text()) == record
    return root


def launch(phase, queue, more):
    assert re.fullmatch(r"mi(_queue[1-9][0-9]*)?", queue)
    assert 1 <= more <= 64
    root = ready()
    assert (root.parent / queue).resolve(strict=True) == root.parent / queue
    if phase in ("recover", "window"):
        module = "wsp.recover" if phase == "recover" else "wsp.window_chain"
        fresh = ["--fresh"] if queue == "mi" else []
        invoke(WRK, module, queue, *fresh, "--more", more)
    elif phase == "mixed":
        assert queue != "mi"
        invoke(WRK, "wsp.mixed", queue, "--more", more)
    elif phase == "bounded":
        invoke(WRK, "wsp.bounded", queue, "--more", more)
    elif phase in ("preview", "handoff"):
        assert queue != "mi"
        invoke(WRK, "wsp.handoff", queue, *(["--commit"] if phase == "handoff" else []))
    else:
        assert queue == "mi"
        if phase == "retry":
            invoke(WRK, "wsp.final_dialog", queue)
        elif phase == "recheck":
            invoke(WRK, "wsp.residuals", queue, "--more", more)
        elif phase == "score":
            invoke(WRK, "wsp.evaluate", "mi", "score", "--checkpoint", MODEL)
        elif phase == "covered":
            invoke(WRK, "wsp.covered", "mi", "--score-complete", "--record")
            identical(OUT / "covered-mi.json", E / "covered-mi.json")
            identical(root / "events.jsonl", E / "bfcl-all-events.jsonl")
        else:
            assert phase == "verify"


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    p = argparse.ArgumentParser()
    p.add_argument(
        "phase",
        choices=[
            "verify",
            "recover",
            "window",
            "mixed",
            "bounded",
            "preview",
            "handoff",
            "retry",
            "recheck",
            "score",
            "covered",
        ],
    )
    p.add_argument("queue", nargs="?", default="mi")
    p.add_argument("--more", type=int, default=2)
    a = p.parse_args()
    launch(a.phase, a.queue, a.more)
