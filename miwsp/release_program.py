"""Package the chosen independent development program, including its controls.

No optimizer and no data-dependent search here. Every component must already
have been generated and evaluated in the independent development series.
The only model file opened for arithmetic is the original Qwen checkpoint.
"""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import os
import subprocess
import sys
import json
import re
from .common import BASE, ROOT, OUT, RELEASE, HOME, save, torch, model_at, digest
from .free import program, fingerprint
from .weights import export, read, variant, rebuild, audit, patched, check_origin
from .staging import compare

DEST = ROOT / "models/Qwen3-1.7B-MI-WSP"
CHOICE = HOME / "chosen.json"


def configuration():
    return json.loads(CHOICE.read_text())


def intervals(ops):
    """Reject accidental overlaps, allowing one declared rank-two Q update.

    The mean is added to each region first, then the signed contrast is
    added to the *rounded* weights. Collect the final region only once.
    """
    regions = defaultdict(list)
    paired = set()
    for op in ops:
        rows, columns = op.region
        aim = re.fullmatch(r"(aim[a-z0-9]+)_([01])_([0-9]+)(_shuffle)?", op.label)
        if op.op == "q" and op.layer == 21 and aim:
            prefix, component, start, shuffle = aim.groups()
            assert int(start) == rows.start
            key = (prefix, shuffle, rows.start, rows.stop, columns.start, columns.stop)
            if component == "0":
                paired.add(key)
            elif key in paired:
                paired.remove(key)
                continue
        for r, c in regions[op.target]:
            assert (
                rows.start >= r.stop
                or rows.stop <= r.start
                or columns.start >= c.stop
                or columns.stop <= c.start
            ), op.meta()
        regions[op.target].append((rows, columns))
    return regions


def scramble(m, ops, seed):
    """Control preserves reads and permutes BF16 write columns in residual space.

    The same permutation preserves relative geometry between opposite
    branches. Permute the installed vector, never its difference from the
    old weights. For an attention update permute within the changed rows.
    """
    gen = torch.Generator(device="cpu").manual_seed(seed)
    index = torch.randperm(2048, generator=gen)
    cache = {}
    shuffled = []
    for op in ops:
        if op.op == "down":
            assert (
                len(op.write) == 2048 and op.read.tolist() == [1.0] and op.scale == 1.0
            )
            w = m.get_parameter(op.target).detach()
            saved = patched(w, op.target, [op])[:, op.column]
            out = op.changed(
                label=op.label + "_shuffle",
                write=saved[index].float() - w[:, op.column].float(),
            )
            verify = patched(w, out.target, [out])[:, op.column]
            assert torch.equal(verify, saved[index])
        elif op.op in ("q", "v", "k", "o"):
            length = len(op.write)
            if length not in cache:
                cache[length] = torch.randperm(length, generator=gen)
            out = op.changed(label=op.label + "_shuffle", write=op.write[cache[length]])
        elif op.op in ("up", "gate"):
            out = op
        else:
            raise ValueError(op)
        shuffled.append(out)
    assert any(a is not b for a, b in zip(ops, shuffled))
    return shuffled


def isolated(recipe, threads):
    """Reproduce a component compiled in a fresh process with its own thread count.

    A cached factorization at another thread count can move an FP32
    factor across a BF16 rounding boundary. Never substitute an edited
    template or round two slightly different plans to a common accuracy.
    """
    assert type(threads) is int and 1 <= threads <= 32
    script = (
        "from miwsp.common import model_at\n"
        "from miwsp.free import program\n"
        "from miwsp.weights import export\n"
        "from pathlib import Path\n"
        "import sys\n"
        "path,recipe=sys.argv[1:]\n"
        "export(Path(path),program(model_at(),recipe),recipe)\n"
    )
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(threads),
        MKL_NUM_THREADS=str(threads),
        MI_THREADS=str(threads),
        CUDA_VISIBLE_DEVICES="",
    )
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "derived"
        subprocess.run(
            [sys.executable, "-c", script, str(path), recipe],
            check=True,
            cwd=ROOT,
            env=env,
        )
        return read(path)


def assemble(m, config):
    arms = {}
    all_ops = []
    isolated_threads = config.get("isolated_compiler_threads", {})
    assert set(isolated_threads) <= config["components"].keys()
    if "compiler_threads" in config:
        assert torch.get_num_threads() == config["compiler_threads"]
    for name, recipe in config["components"].items():
        assert name not in ("base", "primary", "mi", "shuffled") and name.isalnum()
        ops = (
            isolated(recipe, isolated_threads[name])
            if name in isolated_threads
            else program(m, recipe)
        )
        arms[name] = (ops, recipe)
        all_ops += ops
    intervals(all_ops)
    arms["mi"] = (all_ops, " + ".join(config["components"].values()))
    seed = config["seed"]
    arms["shuffled"] = (
        scramble(m, all_ops, seed),
        f"Same read vectors with permuted writes. Seed {seed}.",
    )
    for name, selection in config.get("additional", {}).items():
        assert name not in arms
        ops = [op for k in selection for op in arms[k][0]]
        intervals(ops)
        arms[name] = (ops, " + ".join(arms[k][1] for k in selection))
    return arms


def compile_at(folder=RELEASE, dest=DEST):
    check_origin(BASE)
    config = configuration()
    m = model_at()
    old = fingerprint(m)
    arms = assemble(m, config)
    # Require exact identity with the named development run before any
    # checkpoint is written, including FP32 factors and operation order.
    from .archive_trials import BACKUP

    compare(arms["mi"][0], read(BACKUP / config["development_mirror"]))
    report = dict(
        original=old,
        compiler_threads=torch.get_num_threads(),
        isolated_compiler_threads=config.get("isolated_compiler_threads", {}),
        variants={},
    )
    for name, (ops, title) in arms.items():
        sub = folder / name
        if not sub.exists():
            export(sub, ops, title)
        compare(ops, read(sub))
        with variant(m, ops):
            sha = fingerprint(m)
        assert sha != old and fingerprint(m) == old
        values = dict(
            sha256=sha, recipe=digest(sub / "recipe.json"), operations=len(ops)
        )
        if name == "mi":
            info = audit(BASE, dest, sub) if dest.exists() else rebuild(BASE, dest, sub)
            if not (sub / "manifest.json").exists():
                save(sub / "manifest.json", info)
            assert fingerprint(model_at(dest)) == sha
            values.update(
                verified=info["verified_tensors"], changed=info["changed_entries"]
            )
        report["variants"][name] = values
        print(name, title, values, flush=True)
    check_origin(BASE)
    if (folder / "compiled.json").exists():
        assert json.loads((folder / "compiled.json").read_text()) == report
    else:
        save(folder / "compiled.json", report)
    return report


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--folder", type=Path, default=RELEASE)
    ap.add_argument("--dest", type=Path, default=DEST)
    a = ap.parse_args()
    if not __debug__:
        raise RuntimeError("Enable Python assertions")
    if (OUT / "LOCK.json").exists() and (a.folder == RELEASE or a.dest == DEST):
        raise RuntimeError(
            "The sealed release must not be overwritten. Use two fresh paths."
        )
    compile_at(a.folder, a.dest)
