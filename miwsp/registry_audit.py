"""Replay every distinct development matrix with an independent parser.

Only the raw base shards, staged numerical archives and registry are read.
Verify identities across programs by recomputing operation digests, even
when a previously checked matrix is not recomputed.
"""

from collections import defaultdict
from pathlib import Path
from argparse import ArgumentParser
import json, hashlib
import numpy as np
from .bitcheck import header, array, update, sha, target

ROOT = Path(__file__).resolve().parent.parent
E = ROOT / "miwsp/evidence"
BASE = ROOT / "models/Qwen3-1.7B"


def fingerprint(x):
    return hashlib.sha256(x).hexdigest()


def check():
    table = E / "registry.json"
    reg = json.loads(table.read_text())
    meta = E / "staged-programs.json"
    assert reg["sha256"] == sha(meta)
    entries = json.loads(meta.read_text())
    assert entries.keys() == reg["stages"].keys()
    idx = json.loads((BASE / "model.safetensors.index.json").read_text())["weight_map"]
    assert all(sha(BASE / k) == v for k, v in reg["model"].items())
    files = {n: header(BASE / n) for n in set(idx.values())}
    seen = set()
    observed = {}
    numel = 0
    for ii, (name, info) in enumerate(entries.items(), 1):
        sub = E / "programs" / name
        assert all(sha(sub / p) == h for p, h in info["sha256"].items())
        plan = json.loads((sub / "recipe.json").read_text())
        assert (
            plan["description"] == info["recipe"]
            and plan["source_sha256"] == reg["model"]
        )
        archive = sub / "factors.safetensors"
        assert plan["factors_sha256"] == sha(archive)
        layout = header(archive)
        assert len(layout[1]) == 2 * info["operations"] == 2 * len(plan["operations"])
        groups = defaultdict(list)
        for j, op in enumerate(plan["operations"]):
            key = target(op)
            assert key == op["target"]
            v = array(archive, layout, f"{j}.write", "F32")
            u = array(archive, layout, f"{j}.read", "F32")
            groups[key].append((op, v, u))
        ref = reg["stages"][name]
        assert ref["tensors"].keys() == groups.keys()
        for k, steps in groups.items():
            term = []
            for op, v, u in steps:
                cut = {t: item for t, item in op.items() if t != "label"}
                term.append([cut, fingerprint(u), fingerprint(v)])
            group = fingerprint(json.dumps(term, sort_keys=True).encode())
            assert group == ref["tensors"][k]
            if group in seen:
                continue
            saved = reg["tensors"][group]
            assert saved["target"] == k and saved["operations"] == len(steps)
            path = idx[k]
            a = array(BASE / path, files[path], k, "BF16")
            assert fingerprint(a) == saved["original"]
            b = np.array(a)
            for step, v, u in steps:
                update(b, step, v, u)
            assert fingerprint(b) == saved["edited"], (name, k)
            assert int(np.count_nonzero(a != b)) == saved["changed"]
            observed[group] = saved["changed"]
            numel += int(b.size)
            seen.add(group)
        assert ref["changed"] == sum(observed[x] for x in ref["tensors"].values())
        if ii % 100 == 0:
            print("Replayed", ii, len(seen), flush=True)
    assert seen == reg["tensors"].keys()
    return dict(
        programs=len(entries),
        distinct_matrix_programs=len(seen),
        matrix_entries_compared=numel,
        operations=sum(p["operations"] for p in entries.values()),
        manifest=reg["sha256"],
        registry=sha(table),
        mismatches=0,
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    ap = ArgumentParser()
    ap.add_argument("--record", action="store_true")
    a = ap.parse_args()
    r = check()
    p = E / "matrix-audit.json"
    if a.record:
        assert not (E / "LOCK.json").exists()
        p.write_text(json.dumps(r, indent=2) + "\n")
    if p.exists():
        assert json.loads(p.read_text()) == r
    print(r)
