"""Recheck the locked study, copied runner identities and evaluation coverage.

Does not read any benchmark questions, answers, or per-example results.
Default mode skips the local scratch directory. Release
patches and records are always checked. Computational scratch can be rebuilt.
"""

from argparse import ArgumentParser
import json
from pathlib import Path

from .evaluate import LOCK, BASE, ROOT, WORK, hash_file


def check_files(records, directory=ROOT):
    for name, expected in records.items():
        source = directory / name
        if not source.is_file() or hash_file(source) != expected:
            raise ValueError(f"Missing or changed input: {source}")
    return len(records)


def pinned(path):
    return {
        s.split(maxsplit=1)[1]: s.split(maxsplit=1)[0]
        for s in path.read_text().splitlines()
        if s.strip()
    }


def verify(heavy=False, runs=False, require=()):
    info = json.loads(LOCK.read_text())
    results = {
        "primary": info["primary"],
        "time": info["time_utc"],
        "lock_sha256": hash_file(LOCK),
        "scripts": check_files({f"scripts/{k}.py": v for k, v in info["scripts"].items()}),
        "source_files": check_files(info["sources"]),
        "bfcl_python_files": check_files(info["bfcl_python"]),
        "sealed_files": check_files(info["evidence"]),
    }
    if heavy:
        for name in ("original", "design"):
            results[name] = check_files(pinned(ROOT / f"wsp/evidence/{name}.sha256"))
        results["models"] = {}
        for tag, model in info["models"].items():
            if tag == "base":
                continue
            label = "primary" if tag == "edited" else tag
            manifest = json.loads((ROOT / "wsp/release" / label / "manifest.json").read_text())
            location = (
                BASE.parent / "Qwen3-1.7B-WSP"
                if tag == "edited"
                else WORK.parent / "controls" / tag
            )
            results["models"][tag] = check_files(manifest["checkpoint_sha256"], location)
            if any(
                p.is_symlink() or p.samefile(BASE / p.name)
                for p in location.iterdir()
                if p.is_file()
            ):
                raise RuntimeError(f"Linked file in {tag}")
            if not model["sha256"].items() <= manifest["checkpoint_sha256"].items():
                raise ValueError(f"Unexpected locked model {tag}")
    if runs:
        summary = {}
        for home in sorted(WORK.iterdir()):
            if not home.is_dir():
                continue
            metadata = json.loads((home / "evidence.json").read_text())
            tags = [
                tag
                for tag, model in info["models"].items()
                if model["sha256"] == metadata["sha256"]
            ]
            if len(tags) != 1 or home.name in info["models"] and home.name != tags[0]:
                raise ValueError(f"Model identity mismatch: {home}")
            if (
                metadata["scripts"] != info["scripts"]
                or Path(metadata["model"]) != (home / "models/Qwen3-1.7B").resolve()
            ):
                raise ValueError(f"Runner identity mismatch: {home}")
            check_files({f"{k}.py": v for k, v in info["scripts"].items()}, home / "scripts")
            if heavy:
                check_files(metadata["sha256"], Path(metadata["model"]))
            if (home / "events.jsonl").is_file():
                events = list(map(json.loads, (home / "events.jsonl").read_text().splitlines()))
                summary[home.name] = dict(
                    tag=tags[0],
                    completed=[e["phase"] for e in events if e["returncode"] == 0],
                    failures=[e["phase"] for e in events if e["returncode"] != 0],
                )
            else:
                summary[home.name] = dict(tag=tags[0], completed=[], failures=[])
        results["runs"] = summary
        for tag in require:
            need = {"single", "score-single"}
            if tag in ("base", "edited"):
                need = {"single", "subset", "dialog", "score", "score-subset"}
            missing = need - set(summary[tag]["completed"])
            if missing:
                raise RuntimeError(f"{tag} missing {missing}")
    return results


if __name__ == "__main__":
    ap = ArgumentParser(description=__doc__)
    ap.add_argument(
        "--heavy", action="store_true", help="Also rehash all checkpoints and development inputs"
    )
    ap.add_argument(
        "--runs", action="store_true", help="Check runner metadata and report completed phases"
    )
    ap.add_argument("--require-primary", action="store_true")
    ap.add_argument("--require-controls", action="store_true")
    args = ap.parse_args()
    require = []
    if args.require_primary:
        require.extend(["base", "edited"])
    if args.require_controls:
        require.extend(
            k for k in json.loads(LOCK.read_text())["models"] if k not in ("base", "edited")
        )
    print(json.dumps(verify(args.heavy, args.runs or bool(require), require), indent=2))
