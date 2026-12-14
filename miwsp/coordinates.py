"""Account for each installed row/column or head block in the final BF16 files.

Report the actual numerical rank in storage and energy along the intended
low-rank update. Deliberately read the disks. Never infer the installed
coefficients by truncating the floating point recipe.
"""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
import json, csv, io
import numpy as np
from .bitcheck import header, array, upper, sha, target, update

ROOT = Path(__file__).resolve().parent.parent
HERE = ROOT / "miwsp"
DATA = HERE / "evidence"
ORIGINAL = ROOT / "models/Qwen3-1.7B"
EDITED = ROOT / "models/Qwen3-1.7B-MI-WSP"
RELEASE = HERE / "release"


def component_ids(root):
    q = json.loads((root / "chosen.json").read_text())
    out = {}
    for name in q["components"]:
        plan = root / "release" / name / "recipe.json"
        ops = json.loads(plan.read_text())["operations"]
        for op in ops:
            assert op["label"] not in out
            out[op["label"]] = (name, op)
    return out


def norm(u):
    return float(np.linalg.norm(u))


def summarize(before, after, expected, r):
    change = after - before
    amount = norm(change)
    assert min(norm(before), norm(after), norm(expected), amount) > 0

    def cos(x, y):
        return float(np.sum(x * y)) / (norm(x) * norm(y))

    sig = np.linalg.svd(change, compute_uv=False)
    intended = np.linalg.svd(expected, compute_uv=False)
    eps = max(change.shape) * np.finfo(np.float64).eps
    assert norm(intended[r:]) < 1e-10 * norm(intended)
    return dict(
        original_norm=norm(before),
        installed_norm=norm(after),
        change_norm=amount,
        max_abs_change=float(np.abs(change).max()),
        relative_to_region=amount / norm(before),
        cosine_old_new=cos(before, after),
        cosine_update=cos(change, expected),
        relative_rounding_error=norm(change - expected) / norm(expected),
        numerical_rank=int(np.sum(sig > eps * sig[0])),
        effective_rank_99=int(np.searchsorted(np.cumsum(sig**2), 0.99 * np.sum(sig**2)))
        + 1,
        first_energy=float(sig[0] ** 2 / np.sum(sig**2)),
        retained_energy=float(np.sum(sig[:r] ** 2) / np.sum(sig**2)),
    )


def records(patch, base, destination, component):
    bank = patch / "factors.safetensors"
    plan = json.loads((patch / "recipe.json").read_text())
    assert sha(bank) == plan["factors_sha256"]
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    info = header(bank)
    regions = defaultdict(list)
    for j, op in enumerate(plan["operations"]):
        v = array(bank, info, f"{j}.write", "F32")
        u = array(bank, info, f"{j}.read", "F32")
        key = target(op)
        assert key == op["target"]
        tag = "unassigned"
        if component:
            tag, data = component[op["label"]]
            assert data == op
        indexer = (tag, key, op["row"], op["height"], op["column"], op["width"])
        regions[indexer].append((j, op, v, u))
    if component:
        assert len(component) == len(plan["operations"])
    source = {shard: header(base / shard) for shard in set(index.values())}
    if destination:
        edited = {shard: header(destination / shard) for shard in source}
    for (name, key, row, height, column, width), ops in regions.items():
        j, first, _, _ = ops[0]
        file = index[key]
        handle = array(base / file, source[file], key, "BF16")
        rect = (slice(row, row + height), slice(column, column + width))
        a = handle[rect]
        b = np.array(a)
        ideal = np.zeros(a.shape, np.float64)
        for n, o, v, u in ops:
            # In the extracted rectangle both offsets are now zero.
            op = dict(o, row=0, column=0)
            update(b, op, v, u)
            ideal += np.outer(v.astype(np.float64), u.astype(np.float64)) * o["scale"]
        if destination:
            actual = array(destination / file, edited[file], key, "BF16")[rect]
            assert np.array_equal(actual, b)
        yield dict(
            component=name,
            layer=first["layer"],
            matrix=first["op"],
            target=key,
            first_row=row,
            rows=height,
            first_column=column,
            columns=width,
            operations=" ".join(str(n) for n, _, _, _ in ops),
            labels=" ".join(q["label"] for _, q, _, _ in ops),
            changed=int(np.count_nonzero(a != b)),
            entries=int(a.size),
            directions=len(ops),
            **summarize(
                upper(a).astype(np.float64),
                upper(b).astype(np.float64),
                ideal,
                len(ops),
            ),
        )


def audit(destination=EDITED, *, folder=RELEASE / "mi", record=False):
    final = folder == RELEASE / "mi"
    if record:
        assert final and not (DATA / "LOCK.json").exists()
    items = list(
        records(folder, ORIGINAL, destination, component_ids(HERE) if final else None)
    )
    changed = sum(t["changed"] for t in items)
    about = dict(
        regions=len(items),
        changed=changed,
        operations=sum(t["directions"] for t in items),
    )
    if final:
        manifest = json.loads((folder / "manifest.json").read_text())
        assert changed == manifest["changed_entries"]
        for key, report in manifest["changes"].items():
            cells = [v for v in items if v["target"] == key]
            assert sum(v["changed"] for v in cells) == report["changed"]
            assert np.isclose(
                sum(c["change_norm"] ** 2 for c in cells) ** 0.5,
                report["frobenius"],
                rtol=1e-9,
            )
        file = DATA / "coordinates.csv"
        f = io.StringIO()
        writer = csv.DictWriter(f, fieldnames=list(items[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(items)
        if record:
            file.write_text(f.getvalue())
        if file.exists():
            old = list(csv.DictReader(io.StringIO(file.read_text())))
            for row, a in zip(items, old, strict=True):
                assert a.keys() == row.keys()
                for k, v in row.items():
                    if isinstance(v, float):
                        assert np.isclose(float(a[k]), v, rtol=1e-9, atol=1e-13)
                    else:
                        assert a[k] == str(v), (k, v, a[k])
    print(about)
    for v in items:
        if v["directions"] > 1 or min(v["rows"], v["columns"]) > 1:
            print(
                v["matrix"],
                v["first_row"],
                v["directions"],
                v["numerical_rank"],
                v["effective_rank_99"],
                v["retained_energy"],
                v["relative_rounding_error"],
                flush=True,
            )
    return items


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    p = ArgumentParser()
    p.add_argument("--record", action="store_true")
    p.add_argument("--stage")
    a = p.parse_args()
    if a.stage:
        assert not a.record and a.stage.isalnum()
        audit(None, folder=HERE / "work/plans" / ("stage-" + a.stage))
    else:
        audit(record=a.record)
