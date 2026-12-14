"""Fixed rectangular rank-one writes. Every operation rounds back to BF16.

All arithmetic that creates a stored weight is on CPU so the reconstruction
does not depend on the GPU. Includes a reversible context for diagnostic
model switches and a compact, non-pickle release format.
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, replace
from pathlib import Path
import hashlib
import json
import math
import shutil
import tempfile
from safetensors.torch import load_file, save_file
from safetensors import safe_open
import torch
from wsp.evaluate import BASE, hash_file as digest
from wsp.checkpoint import (
    check_origin,
    inventory,
    header,
    INDEX,
    ORIGIN,
    origin,
    write_json as save,
)

GROUPS = {k: "self_attn" for k in "qkvo"}
GROUPS.update({k: "mlp" for k in ("up", "gate", "down")})


@dataclass(frozen=True)
class Piece:
    label: str
    layer: int
    op: str
    write: torch.Tensor
    read: torch.Tensor
    scale: float = 1.0
    row: int = 0
    column: int = 0

    @property
    def target(self):
        return f"model.layers.{self.layer}.{GROUPS[self.op]}.{self.op}_proj.weight"

    @property
    def region(self):
        return (
            slice(self.row, self.row + len(self.write)),
            slice(self.column, self.column + len(self.read)),
        )

    def meta(self):
        return dict(
            label=self.label,
            layer=self.layer,
            op=self.op,
            target=self.target,
            scale=self.scale,
            row=self.row,
            column=self.column,
            height=len(self.write),
            width=len(self.read),
        )

    def changed(self, **kw):
        return replace(self, **kw)

    def apply(self, weight):
        assert weight.device.type == "cpu" and weight.dtype == torch.bfloat16
        assert self.row >= 0 and self.column >= 0 and 0 <= self.layer < 28
        assert self.write.ndim == self.read.ndim == 1 and math.isfinite(self.scale)
        assert self.write.isfinite().all() and self.read.isfinite().all()
        increment = torch.outer(self.write.float().cpu(), self.read.float().cpu())
        chosen = weight[self.region]
        assert chosen.shape == increment.shape
        # Separate multiply and addition are part of the recipe.
        v = chosen.float() + increment.mul(self.scale)
        assert v.isfinite().all()
        chosen.copy_(v.to(chosen))


def patched(weight, name, ops):
    applicable = [s for s in ops if s.target == name]
    if not applicable:
        return weight
    y = weight.cpu().clone()
    for op in applicable:
        op.apply(y)
    return y


@contextmanager
def variant(model, ops):
    with torch.inference_mode():
        weights = {s.target: model.get_parameter(s.target) for s in ops}
        saved = {k: v.detach().clone() for k, v in weights.items()}
        try:
            for name, w in weights.items():
                w.copy_(patched(w, name, ops))
            yield model
        finally:
            for name, w in weights.items():
                w.copy_(saved[name])
                assert torch.equal(w.view(torch.int16), saved[name].view(torch.int16))


def export(folder, ops, desc):
    assert ops
    folder.mkdir(exist_ok=False, parents=True)
    data = {}
    for i, op in enumerate(ops):
        for side in ("read", "write"):
            data[f"{i}.{side}"] = (
                getattr(op, side).detach().cpu().float().contiguous().clone()
            )
    path = folder / "factors.safetensors"
    save_file(data, path)
    save(
        folder / "recipe.json",
        dict(
            revision=ORIGIN,
            base="Qwen/Qwen3-1.7B",
            source_sha256=origin(),
            factors_sha256=digest(path),
            description=desc,
            formula="BF16(FP32(submatrix) + FP32(outer(write,read)) * FP32(scale)) in listed order",
            operations=[s.meta() for s in ops],
        ),
    )


def read(folder):
    obj = json.loads((folder / "recipe.json").read_text())
    assert obj["revision"] == ORIGIN and obj["source_sha256"] == origin()
    assert obj["factors_sha256"] == digest(folder / "factors.safetensors")
    data = load_file(folder / "factors.safetensors")
    ops = []
    for i, s in enumerate(obj["operations"]):
        op = Piece(
            s["label"],
            s["layer"],
            s["op"],
            data[f"{i}.write"],
            data[f"{i}.read"],
            s["scale"],
            s["row"],
            s["column"],
        )
        assert op.meta() == s
        ops.append(op)
    assert len(data) == 2 * len(ops) > 0
    return ops


def audit(base, dest, folder):
    ops = read(folder)
    files = check_origin(base)
    measured = inventory(dest)
    assert files.keys() == measured.keys()
    changes = {}
    count = total = 0
    idx = json.loads((base / INDEX).read_text())["weight_map"]

    def sha(v):
        return hashlib.sha256(
            v.contiguous().view(torch.uint8).numpy().tobytes()
        ).hexdigest()

    for file in files:
        a, b = base / file, dest / file
        assert not a.samefile(b) and not b.is_symlink()
        if a.suffix != ".safetensors":
            assert files[file] == measured[file]
            continue
        assert header(a) == header(b)
        with safe_open(a, framework="pt") as src, safe_open(b, framework="pt") as dst:
            for key in src.keys():
                assert idx[key] == file
                x, y = src.get_tensor(key), dst.get_tensor(key)
                assert x.dtype == y.dtype == torch.bfloat16
                count += 1
                total += x.numel()
                ref = patched(x, key, ops)
                if not torch.equal(ref.view(torch.int16), y.view(torch.int16)):
                    raise RuntimeError(f"Reconstruction mismatch for {key}")
                if ref is not x:
                    delta = y.float() - x.float()
                    n = int(x.view(torch.int16).ne(y.view(torch.int16)).sum())
                    changes[key] = dict(
                        changed=n,
                        shape=list(x.shape),
                        original=sha(x),
                        edited=sha(y),
                        max_abs=float(delta.abs().max()),
                        frobenius=float(delta.double().norm()),
                        relative=float(delta.double().norm() / x.double().norm()),
                    )
    assert changes.keys() == {op.target for op in ops}
    manifest = dict(
        sha256=measured,
        verified_tensors=count,
        entries=total,
        changes=changes,
        changed_entries=sum(w["changed"] for w in changes.values()),
    )
    if (folder / "manifest.json").exists():
        prior = json.loads((folder / "manifest.json").read_text())
        for k in changes:
            for name in ("relative", "frobenius"):
                assert math.isclose(
                    prior["changes"][k][name], changes[k][name], rel_tol=1e-9
                )
                changes[k][name] = prior["changes"][k][name]
        assert manifest == prior
    return manifest


def rebuild(base, dest, folder):
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(dest)
    files = check_origin(base)
    ops = read(folder)
    idx = json.loads((base / INDEX).read_text())["weight_map"]
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".mi-stage-") as tmp:
        stage = Path(tmp) / "copy"
        stage.mkdir()
        for f in files:
            shutil.copyfile(base / f, stage / f)
        for key in sorted({s.target for s in ops}):
            f = idx[key]
            with safe_open(base / f, framework="pt") as src:
                value = patched(src.get_tensor(key), key, ops)
            start, h = header(stage / f)
            p, q = h[key]["data_offsets"]
            raw = value.contiguous().view(torch.uint8).numpy().tobytes()
            assert q - p == len(raw) and h[key]["dtype"] == "BF16"
            with (stage / f).open("r+b") as fp:
                fp.seek(start + p)
                fp.write(raw)
        check = audit(base, stage, folder)
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        stage.rename(dest)
    return check


if __name__ == "__main__":
    from argparse import ArgumentParser

    ap = ArgumentParser()
    ap.add_argument("action", choices=["verify", "rebuild"])
    ap.add_argument("folder", type=Path)
    ap.add_argument("dest", type=Path)
    ap.add_argument("--base", type=Path, default=BASE)
    a = ap.parse_args()
    torch.set_num_threads(4)
    result = (rebuild if a.action == "rebuild" else audit)(a.base, a.dest, a.folder)
    print(json.dumps(result, indent=2))
