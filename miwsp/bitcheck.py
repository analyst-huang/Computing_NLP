"""Independent Qwen weight verification with Python, NumPy and raw bytes.

Parse safetensors headers without a modeling library. Reapply edits from
the serialized factors and integer BF16 rounding. Check every tensor in
both files. No imports from the compiler, PyTorch or safetensors.
"""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import numpy as np


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def header(path):
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        assert 0 < n < 100_000_000
        text = f.read(n)
    h = json.loads(text)
    h.pop("__metadata__", None)
    prev = 0
    for k, v in sorted(h.items(), key=lambda kv: kv[1]["data_offsets"][0]):
        a, b = v["data_offsets"]
        assert 0 <= a == prev < b
        assert b - a == int(np.prod(v["shape"])) * {"F32": 4, "BF16": 2}[v["dtype"]]
        prev = b
    assert n + 8 + prev == path.stat().st_size
    return n + 8, h, text


def array(fp, head, key, kind):
    offset, h, _ = head
    info = h[key]
    assert info["dtype"] == kind
    dtype = {"F32": "<f4", "BF16": "<u2"}[kind]
    return np.memmap(
        fp,
        dtype=dtype,
        mode="r",
        offset=offset + info["data_offsets"][0],
        shape=tuple(info["shape"]),
    )


def upper(bits):
    return np.left_shift(bits.astype("<u4"), np.uint32(16)).view("<f4")


def nearest(x):
    # Add 0x7fff plus the retained low bit. An exact halfway rounds
    # upward only when the high half would otherwise end with a one.
    assert x.dtype == np.float32 and np.isfinite(x).all()
    w = x.view("<u4")
    plus = ((w >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    return ((w + plus) >> np.uint32(16)).astype("<u2")


def update(y, op, v, u):
    i, j = op["row"], op["column"]
    assert i >= 0 and j >= 0
    assert u.shape == (op["width"],) and v.shape == (op["height"],)
    z = y[i : i + len(v), j : j + len(u)]
    delta = np.multiply.outer(v, u)
    assert z.shape == delta.shape and delta.dtype == np.float32
    np.multiply(delta, np.float32(op["scale"]), out=delta)
    z[:] = nearest(np.add(upper(z), delta, dtype=np.float32))


def target(o):
    block = {
        "q": "self_attn",
        "k": "self_attn",
        "v": "self_attn",
        "o": "self_attn",
        "gate": "mlp",
        "up": "mlp",
        "down": "mlp",
    }[o["op"]]
    return f'model.layers.{o["layer"]}.{block}.{o["op"]}_proj.weight'


def verify(patch, base, destination=None):
    config = json.loads((patch / "recipe.json").read_text())
    bank = patch / "factors.safetensors"
    assert sha(bank) == config["factors_sha256"]
    info = header(bank)
    ref = config["source_sha256"]
    assert config["revision"] == "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"
    assert all(Path(k).name == k and sha(base / k) == v for k, v in ref.items())
    index = json.loads((base / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    if destination:
        assert destination.resolve() != base.resolve()
        assert sorted(d.name for d in destination.iterdir() if d.is_file()) == sorted(
            ref
        )
        for k in ref:
            assert not (destination / k).is_symlink() and not (
                destination / k
            ).samefile(base / k)
            if not k.endswith(".safetensors"):
                assert sha(destination / k) == ref[k]
    ops = defaultdict(list)
    assert len(info[1]) == 2 * len(config["operations"])
    for i, o in enumerate(config["operations"]):
        key = target(o)
        assert key == o["target"] and key in index
        ops[key].append(
            (
                o,
                array(bank, info, f"{i}.write", "F32"),
                array(bank, info, f"{i}.read", "F32"),
            )
        )
    changes = {}
    seen = set()
    count = 0
    tied = {}
    for shard in sorted(set(index.values())):
        assert shard in ref and shard.endswith(".safetensors")
        head = header(base / shard)
        if destination:
            assert head == header(destination / shard)
        for key in sorted(head[1]):
            assert key not in seen and index[key] == shard
            seen.add(key)
            a = array(base / shard, head, key, "BF16")
            count += int(a.size)
            if key in ("model.embed_tokens.weight", "lm_head.weight"):
                assert key not in ops and a.shape == (151936, 2048)
                tied[key] = hashlib.sha256(a).hexdigest()
            if key in ops:
                b = np.array(a)
                for o, v, u in ops[key]:
                    update(b, o, v, u)
                n = int(np.count_nonzero(a != b))
                changes[key] = dict(
                    operations=len(ops[key]),
                    entries=n,
                    total=int(b.size),
                    original=hashlib.sha256(a).hexdigest(),
                    edited=hashlib.sha256(b).hexdigest(),
                )
            else:
                b = a
            if destination:
                dest = array(destination / shard, head, key, "BF16")
                for offset in range(0, len(dest), 4096):
                    if not np.array_equal(
                        dest[offset : offset + 4096], b[offset : offset + 4096]
                    ):
                        raise ValueError(
                            f"Independent bit check failed on {key}, from row {offset}"
                        )
    assert seen == set(index) and len(seen) == 311 and count == 2031739904
    assert json.loads((base / "config.json").read_text())["tie_word_embeddings"]
    assert len(tied) == 2 and len(set(tied.values())) == 1
    distinct = count - 151936 * 2048
    assert distinct == 1720574976
    assert changes.keys() == ops.keys()
    changed = sum(c["entries"] for c in changes.values())
    report = dict(
        recipe=sha(patch / "recipe.json"),
        factors=sha(bank),
        tensors=len(seen),
        parameters=distinct,
        storage_entries=count,
        tied_tensor_hashes=tied,
        operations=len(config["operations"]),
        changed=changed,
        by_tensor=changes,
        compared_to_disk=destination is not None,
    )
    if (patch / "manifest.json").exists():
        recorded = json.loads((patch / "manifest.json").read_text())
        assert changed == recorded["changed_entries"]
        assert (
            count == recorded["entries"] and len(seen) == recorded["verified_tensors"]
        )
        for k, stats in changes.items():
            expected = recorded["changes"][k]
            assert stats["entries"] == expected["changed"]
            for field in ("original", "edited"):
                assert expected[field] == stats[field]
        if destination:
            assert {k: sha(destination / k) for k in ref} == recorded["sha256"]
    return report


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    p = ArgumentParser()
    p.add_argument("patch", type=Path)
    p.add_argument("destination", type=Path)
    p.add_argument("--base", type=Path, default=Path("models/Qwen3-1.7B"))
    a = p.parse_args()
    print(json.dumps(verify(a.patch, a.base, a.destination), indent=2))
