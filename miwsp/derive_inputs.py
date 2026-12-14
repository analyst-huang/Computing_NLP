"""Numerical derivation audit, separate from use of the portable patch.

Regenerate the components in clean processes with the recorded CPU
settings. Record input files seen during construction, before reading
the archived program for comparison. The hook covers Python 'open' and
explicit torch.load paths. It makes no claim about arbitrary native code
or the transitive contents of earlier caches.
"""

from argparse import ArgumentParser
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory
import json, os, sys, subprocess

ROOT = Path(__file__).resolve().parent.parent
HOME = ROOT / "miwsp"


class Inputs:
    def __init__(self):
        self.key = None
        self.table = defaultdict(set)

    def add(self, source):
        if not self.key or not isinstance(source, (Path, str, bytes)):
            return
        p = Path(os.fsdecode(source)).absolute()
        if not p.is_relative_to(ROOT):
            return
        f = p.relative_to(ROOT).as_posix()
        if p.suffix in (".pyc", ".py") or f.startswith(".venv/"):
            return
        # Only allow local construction observations and the original
        # checkpoint. Dependencies that unexpectedly read data elsewhere
        # in the project are an error, not a silently ignored input.
        if not f.startswith(("miwsp/work/", "miwsp/evidence/", "models/Qwen3-1.7B/")):
            raise RuntimeError("Unexpected input in derivation: " + f)
        if f.startswith(
            (
                "miwsp/work/free/",
                "miwsp/work/protocol/",
                "miwsp/work/plans/",
                "miwsp/evidence/programs/",
            )
        ):
            raise RuntimeError("Disallowed experiment output in derivation: " + f)
        if p.is_file():
            self.table[self.key].add(f)

    def report(self):
        return {k: sorted(paths) for k, paths in self.table.items()}

    def hook(self, event, args):
        if event == "open":
            self.add(args[0])


def one(spec, out):
    from .common import model_at, torch, save
    from .weights import export
    from .free import program

    m = model_at()
    # Avoid treating a temporary .pyc output as a construction input.
    sys.dont_write_bytecode = True
    operation = Inputs()
    sys.addaudithook(operation.hook)
    load = torch.load

    def checked(source, *args, **kwargs):
        operation.add(source)
        if isinstance(source, (Path, str)) and not kwargs.get("weights_only", False):
            raise ValueError("Expected weights_only for local tensor captures")
        return load(source, *args, **kwargs)

    torch.load = checked
    try:
        for name, code in spec.items():
            operation.key = name
            ops = program(m, code)
            operation.key = None
            export(out / name, ops, code)
            print(name, len(ops), len(operation.table[name]), flush=True)
    finally:
        operation.key = None
        torch.load = load
    save(
        out / "files.json",
        dict(threads=torch.get_num_threads(), opened=operation.report()),
    )


def audit(config):
    from .common import digest
    from .weights import read
    from .staging import compare
    from .archive_trials import BACKUP
    from .release_program import intervals

    commands = defaultdict(dict)
    iso = config["isolated_compiler_threads"]
    common = config["compiler_threads"]
    for k, v in config["components"].items():
        commands[(iso[k], k) if k in iso else (common, "")][k] = v
    reads = {}
    paths = {}
    assembled = {}
    with TemporaryDirectory() as tmp:
        for j, ((count, _), commands_in) in enumerate(commands.items()):
            folder = Path(tmp) / str(j)
            folder.mkdir()
            env = dict(
                os.environ,
                MI_THREADS=str(count),
                OMP_NUM_THREADS=str(count),
                MKL_NUM_THREADS=str(count),
                CUDA_VISIBLE_DEVICES="",
            )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "miwsp.derive_inputs",
                    "--part",
                    json.dumps(commands_in),
                    "--out",
                    str(folder),
                ],
                check=True,
                env=env,
                cwd=ROOT,
            )
            d = json.loads((folder / "files.json").read_text())
            assert d["threads"] == count
            for name in commands_in:
                assembled[name] = read(folder / name)
                reads[name] = dict(process=j, threads=count, files=d["opened"][name])
                for item in d["opened"][name]:
                    if item not in paths:
                        p = ROOT / item
                        paths[item] = dict(bytes=p.stat().st_size, sha256=digest(p))
    ops = [o for k in config["components"] for o in assembled[k]]
    intervals(ops)
    where = BACKUP / config["development_mirror"]
    assert where.is_dir()
    compare(ops, read(where))
    return dict(
        mirror=config["development_mirror"],
        operations=len(ops),
        read_groups=reads,
        inputs=paths,
        archive=digest(where / "recipe.json"),
        bytes=sum(v["bytes"] for v in paths.values()),
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    ap = ArgumentParser()
    ap.add_argument("--part")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--record", action="store_true")
    ap.add_argument("--config", type=Path, default=HOME / "chosen.json")
    a = ap.parse_args()
    if a.part:
        one(json.loads(a.part), a.out)
    else:
        from .common import OUT, save

        r = audit(json.loads(a.config.read_text()))
        path = OUT / "construction-inputs.json"
        if a.record:
            assert (
                not (OUT / "LOCK.json").exists()
                and a.config.resolve() == (HOME / "chosen.json").resolve()
            )
            save(path, r)
        if path.exists():
            assert r == json.loads(path.read_text())
        print(r["operations"], len(r["inputs"]), r["bytes"], flush=True)
