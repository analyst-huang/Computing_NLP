"""Package the chosen checkpoint and fix the set to benchmark before scoring.

The CLI is solely for the original study. To reproduce a released checkpoint,
use 'python -m wsp.checkpoint rebuild' instead.
"""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path

from .checkpoint import audit, check_origin, patch_files, read_patch, rebuild, write_json
from .evaluate import LOCK, SCRIPTS, hash_file
from .probe import BASE, WORK, ROOT, EVIDENCE, torch

RELEASE = ROOT / "wsp/release"
DESTINATION = ROOT / "models/Qwen3-1.7B-WSP"
SELECTION = RELEASE / "selection.json"


def destination(tag):
    if tag == "edited":
        return DESTINATION
    if tag == "base":
        return BASE
    return WORK / "controls" / tag


def patch_dir(tag):
    return RELEASE / ("primary" if tag == "edited" else tag)


def stage(recipe):
    key = recipe["name"]
    if "mismatch" in key or "logic_open" in key or "explain" in key:
        return "opening"
    if any(s in key for s in ("omit", "empty", "logic_close")):
        return "arguments"
    if key.startswith(("unit_", "next.")):
        return "sequence"
    raise ValueError(key)


def variants(specs, bank):
    chosen = {"edited": specs}
    for label in ("opening", "arguments"):
        ablation = [s for s in specs if stage(s) == label]
        if ablation:
            chosen[label] = ablation
    if any(stage(s) == "sequence" for s in specs):
        chosen["no_sequence"] = [s for s in specs if stage(s) != "sequence"]
    # Use a fixed permutation on each residual write. All gate and read
    # parameters and all intervention strengths are preserved.
    control = []
    for s in specs:
        if s["op"] == "replace" and s["matrix"] != "down":
            control.append(dict(s))
        else:
            a, b = bank[s["name"]]
            generator = torch.Generator().manual_seed(31919)
            permuted = a[torch.randperm(len(a), generator=generator)]
            alt = s["name"] + ".random"
            if alt in bank:
                assert torch.equal(permuted, bank[alt][0]) and torch.equal(b, bank[alt][1])
            bank[alt] = (permuted, b)
            control.append(dict(s, name=alt))
    chosen["random"] = control
    return chosen


def establish(name, plan, factors):
    if RELEASE.exists():
        raise FileExistsError("Release already exists. Refuse to replace or mix candidates.")
    source = json.loads(plan.read_text())[name]
    bank = torch.load(factors, weights_only=True, map_location="cpu")
    models = variants(source, bank)
    for tag, specs in models.items():
        if destination(tag).exists():
            raise FileExistsError(destination(tag))
    for tag, specs in models.items():
        folder = patch_dir(tag)
        patch_files(folder, specs, bank)
        report = rebuild(BASE, destination(tag), folder)
        write_json(folder / "manifest.json", report)
        print(tag, report["changed_entries"], "BF16 entries", flush=True)
    write_json(SELECTION, dict(primary=name, source_plans=plan.name, models=models))


def validate_release(selection):
    from .derive import observe, derive, check

    # Fresh design-only re-derivation. No use of prior feature caches.
    torch.set_num_threads(2)
    regenerated = derive(*observe())
    torch.set_num_threads(4)
    for tag, specs in selection["models"].items():
        operations, expected = read_patch(patch_dir(tag))
        assert operations == specs
        check(regenerated, expected)
    return True


def digests(files):
    return {str(p.relative_to(ROOT)): hash_file(p) for p in sorted(files) if p.is_file()}


def calibration():
    """One cached decision comparison on independent development queries."""
    from .anchors import panel_frames
    from .scope import inspect
    from .contrast import decision, comparison
    from .probe import load_model
    from .probe_report import responses

    model, tok = load_model(DESTINATION)
    base = decision(torch.load(WORK / "scope-xdev.pt", weights_only=True, map_location="cpu"))
    edit = decision(inspect(model, panel_frames("xdev", tok), tok))
    prior = {r["uid"] for r in responses("base", "xdev") if r["status"] == "ok"}
    table = comparison(base, edit, prior)
    print("Development comparison", table, flush=True)
    write_json(EVIDENCE / "matched-selected.json", table)
    return table["threshold"]


def seal():
    decision = ROOT / "wsp/DECISION.md"
    if not decision.is_file():
        raise FileNotFoundError("Write the independent decision record before locking")
    from .validation import HOLD

    for name in HOLD:
        if list((WORK / "probe").glob(name + "-*.jsonl")):
            raise ValueError(f"Unexpected holdout inference before sealing on {name}")
    if (WORK / "rounds" / "hold").is_dir():
        raise ValueError("Unexpected interactive holdout before sealing")
    selection = json.loads(SELECTION.read_text())
    validate_release(selection)
    threshold = calibration()
    models = {}
    for name in ["base", *selection["models"]]:
        if name == "base":
            hashes = check_origin(BASE)
        else:
            report = audit(BASE, destination(name), patch_dir(name))
            hashes = report["checkpoint_sha256"]
        models[name] = dict(
            sha256={k: v for k, v in hashes.items() if k.endswith(".safetensors")},
            scope=["single", "subset", "dialog"] if name in ("base", "edited") else ["single"],
        )
    for stage_dir in (WORK / "bench").iterdir():
        # Only a fresh baseline may already be running. Never read its outputs.
        if stage_dir.name != "base":
            raise ValueError(f"Unexpected pre-freeze evaluation: {stage_dir}")
        if any(stage_dir.rglob("*_score.json")):
            raise ValueError("Scoring detected before freeze")
    bfcl = ROOT / "third_party/bfcl/bfcl_eval"
    provenance = [
        ROOT / "wsp/PLAN.md",
        ROOT / "wsp/JOURNAL.md",
        ROOT / "wsp/METHOD.md",
        decision,
        *RELEASE.rglob("*"),
        *(ROOT / "wsp/exploration").glob("*"),
        *EVIDENCE.glob("*.sha256"),
        *EVIDENCE.glob("*.json"),
    ]
    snapshot = dict(
        primary=selection["primary"],
        models=models,
        diagnostic_margin_shift=threshold,
        primary_endpoint="Paired total correct over all local single-turn categories",
        secondary=[
            "All local categories, no web",
            "Fixed 366 separately",
            "Individual categories",
            "Measured BFCL components",
            "Cleanly formatted sensitivity",
            "Held-out probes",
        ],
        controls="All ablations are diagnostics. Do not select models or modify weights using BFCL.",
        scripts={s: hash_file(ROOT / f"scripts/{s}.py") for s in SCRIPTS},
        evidence=digests(provenance),
        sources=digests((ROOT / "wsp").glob("*.py")),
        bfcl_python=digests(
            p for p in bfcl.rglob("*.py") if "data" not in p.relative_to(bfcl).parts
        ),
        fresh_handwritten_derivation_matched=True,
        time_utc=datetime.now(timezone.utc).isoformat(),
    )
    with LOCK.open("x") as f:
        json.dump(snapshot, f, sort_keys=True, indent=2)
        f.write("\n")
    print("Frozen", snapshot["primary"], snapshot["time_utc"], hash_file(LOCK))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode", choices=["build", "seal"])
    ap.add_argument("--plans", type=Path)
    ap.add_argument("--name")
    ap.add_argument("--factors", type=Path)
    args = ap.parse_args()
    if LOCK.exists():
        raise FileExistsError("Already frozen")
    torch.set_num_threads(4)
    if args.mode == "build":
        if not all([args.plans, args.name, args.factors]):
            ap.error("build requires a plan file, recipe and factors")
        establish(args.name, args.plans, args.factors)
    else:
        seal()


if __name__ == "__main__":
    main()
