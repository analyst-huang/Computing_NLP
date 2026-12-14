"""Reconstruct every staged program, record bit differences, deduplicate identical writes.

Run after archive_trials archive. No model generation, test data or model mutation.
"""

from argparse import ArgumentParser
from contextlib import ExitStack
import hashlib, json, math, os
import torch
from safetensors import safe_open
from .archive_trials import BACKUP, RECORD, check
from .common import BASE, OUT, RELEASE, HOME, digest, save
from .weights import INDEX, check_origin, read, patched

TABLE = OUT / "registry.json"


def sha(x):
    return hashlib.sha256(
        memoryview(x.contiguous().view(torch.uint8).numpy())
    ).hexdigest()


def signature(op):
    # Labels are annotations, not terms in a numerical computation.
    meta = op.meta()
    del meta["label"]
    return [meta, sha(op.read), sha(op.write)]


def describe(x, y):
    assert x.shape == y.shape and x.dtype == y.dtype == torch.bfloat16
    assert y.isfinite().all()
    d = y.float() - x.float()
    mask = x.view(torch.int16).ne(y.view(torch.int16))
    count = int(mask.sum())
    norm = float(d.double().norm())
    return dict(
        shape=list(x.shape),
        original=sha(x),
        edited=sha(y),
        changed=count,
        rows=int(mask.any(1).sum()),
        columns=int(mask.any(0).sum()),
        value_changes=int(torch.count_nonzero(d)),
        max_abs=float(d.abs().max()),
        frobenius=norm,
        relative=norm / float(x.double().norm()),
    )


@torch.inference_mode()
def build():
    inventory = check_origin(BASE)
    index = json.loads((BASE / INDEX).read_text())["weight_map"]
    programs = json.loads(RECORD.read_text())
    check(programs, BACKUP)
    table = {}
    stages = {}
    with ExitStack() as stack:
        src = {
            p: stack.enter_context(safe_open(BASE / p, framework="pt"))
            for p in set(index.values())
        }
        for i, tag in enumerate(sorted(programs)):
            entries = read(BACKUP / tag)
            keys = {}
            for name in sorted({op.target for op in entries}):
                ops = [op for op in entries if op.target == name]
                data = [signature(op) for op in ops]
                group = hashlib.sha256(
                    json.dumps(data, sort_keys=True).encode()
                ).hexdigest()
                if group not in table:
                    w = src[index[name]].get_tensor(name)
                    y = patched(w, name, ops)
                    assert y is not w
                    table[group] = dict(
                        target=name, operations=len(ops), **describe(w, y)
                    )
                assert table[group]["target"] == name
                keys[name] = group

            def total(k):
                return sum(table[g][k] for g in keys.values())

            assert total("operations") == programs[tag]["operations"]
            stages[tag] = dict(
                tensors=keys,
                changed=total("changed"),
                value_changes=total("value_changes"),
            )
            if (i + 1) % 50 == 0:
                print(i + 1, len(table), flush=True)
    return dict(sha256=digest(RECORD), model=inventory, tensors=table, stages=stages)


def verify(mirror=None):
    info = json.loads(TABLE.read_text())
    index = json.loads(RECORD.read_text())
    assert info["sha256"] == digest(RECORD)
    assert set(index) == set(info["stages"])
    used = {g for v in info["stages"].values() for g in v["tensors"].values()}
    assert used == set(info["tensors"])
    if mirror:
        stage = info["stages"][mirror]
        manifest = json.loads((RELEASE / "mi/manifest.json").read_text())
        assert stage["changed"] == manifest["changed_entries"]
        assert stage["tensors"].keys() == manifest["changes"].keys()
        for k, m in manifest["changes"].items():
            row = info["tensors"][stage["tensors"][k]]
            for a, v in m.items():
                if isinstance(v, float):
                    assert math.isclose(row[a], v, rel_tol=1e-9)
                else:
                    assert row[a] == v
    return info


def compare():
    old = verify()
    rebuilt = build()
    for k, row in old["tensors"].items():
        for metric in ("frobenius", "relative"):
            assert math.isclose(
                row[metric], rebuilt["tensors"][k][metric], rel_tol=1e-9
            )
            rebuilt["tensors"][k][metric] = row[metric]
    assert old == rebuilt


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("action", choices=["create", "verify", "replay"])
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Enable assertions")
    torch.set_num_threads(int(os.environ.get("MI_THREADS", 4)))
    if args.action == "create":
        assert not (OUT / "LOCK.json").exists()
        save(TABLE, build())
    if args.action == "replay":
        compare()
    chosen = HOME / "chosen.json"
    mirror = (
        json.loads(chosen.read_text())["development_mirror"]
        if (RELEASE / "mi/manifest.json").exists()
        else None
    )
    report = verify(mirror)
    print("verified", len(report["stages"]), len(report["tensors"]), mirror)
