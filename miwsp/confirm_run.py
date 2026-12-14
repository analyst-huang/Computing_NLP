"""Confirmation runner, released only after the follow-up commitment."""

from argparse import ArgumentParser
from contextlib import nullcontext
from .common import torch, BASE, RELEASE, ROOT, digest, model_at
from .freeze import verify, PRIOR
from .release_program import configuration, DEST
from .confirm import PANELS
from .fresh import PANELS as SUPPLEMENT
from .ordinary import test
from .plain import PASSAGES
from .fluency import logits
from .free import run, choice, fingerprint
from .sessions import run_sessions
from .summary import get, record

PRIOR_MODEL = ROOT / "models/Qwen3-1.7B-WSP"


def specs():
    cfg = configuration()["confirmation"]
    assert set(cfg["base"]) == set(cfg["mi"]) == set(cfg["primary"])
    assert set(PANELS) <= set(cfg["mi"])
    return cfg


def analyze(device, config):
    for tag, selected in config.items():
        if tag == "base":
            continue
        all_tasks = [k for k in PANELS if k in selected]
        for reference in ("base", "primary") if tag == "mi" else ("base",):
            if all_tasks:
                record(device, tag, all_tasks, reference, "confirm")
            if "new" in selected:
                record(device, tag, ["new"], reference, "confirm")
            for panel in SUPPLEMENT:
                if panel in selected:
                    record(device, tag, [panel], reference, "additional")
            if "xtest" in selected:
                record(device, tag, ["xtest"], reference, "reuse")


def old_files():
    old = get(PRIOR)
    for label, where in [("base", BASE), ("edited", PRIOR_MODEL)]:
        for name, h in old["models"][label]["sha256"].items():
            assert digest(where / name) == h


@torch.inference_mode()
def collect(device, config, names, restrict):
    prior = get(RELEASE / "compiled.json")
    m = model_at(device=device)
    base = fingerprint(m)
    assert base == prior["original"]
    ref, truth = (
        logits(m, PASSAGES)
        if any("ordinary" in config[t] for t in names)
        else (None, None)
    )
    for name in names:
        assert name in config
        allowed = config[name]
        tasks = allowed if not restrict else [k for k in allowed if k in restrict]
        if not tasks:
            continue
        if name in ("mi", "primary"):
            # Load both disk releases directly for generation. The small
            # diagnostic controls instead use their round-tripped programs.
            del m
            m = model_at(DEST if name == "mi" else PRIOR_MODEL, device)
            ctx = nullcontext(m)
        else:
            ctx = choice(m, name)
        with ctx:
            if name not in ("base", "primary"):
                assert fingerprint(m) == prior["variants"][name]["sha256"]
            if "ordinary" in tasks:
                test(m, name, ref, truth)
            if "new" in tasks:
                run_sessions(m, name)
            panels = [k for k in tasks if k not in ("new", "ordinary")]
            if panels:
                run(m, name, panels, record_ids=True)
        if name in ("mi", "primary"):
            del m
            m = model_at(device=device)
        assert fingerprint(m) == base


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    ap.add_argument("--names", nargs="+")
    ap.add_argument(
        "--panels",
        nargs="+",
        choices=["xtest", "new", "ordinary", *PANELS, *SUPPLEMENT],
    )
    ap.add_argument("--summarize", action="store_true")
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify(checkpoint=True)
    old_files()
    cfg = specs()
    if not a.summarize:
        collect(a.device, cfg, a.names or list(cfg), a.panels)
    if a.summarize or not (a.names or a.panels):
        analyze(a.device, cfg)
    verify()
