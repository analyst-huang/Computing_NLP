"""Where could an empty map repair an actual independent response?

Only previously generated xLAM development calls are read here. All
opportunities and risks are counted even if no proposed edit changes them.
Re-encoding is checked against full-vocabulary greedy replay.
"""

from argparse import ArgumentParser
from collections import Counter
from time import perf_counter
import json
from .common import OUT, WORK, torch, model_at, save, tensors, digest
from .stimuli import resources
from .blank import EMPTY, FULL
from .actual_fields import tracehash
from .free import probe_path, cases, fingerprint
from wsp.generate import canonical
from .suffix_screen import Stored
from .offtarget import measure
from contextlib import nullcontext


def rows(name):
    tk, h = resources()
    path = probe_path(name, "xdev", "cuda")
    assert json.loads((OUT / f"free-cuda-{name}--xdev.json").read_text())[
        "output_sha256"
    ] == digest(path)
    out = []
    total = 0
    for c, r in zip(
        cases("xdev"), map(json.loads, path.read_text().splitlines()), strict=True
    ):
        assert c.uid == r["uid"]
        if r["status"] not in ("ok", "args") or not c.calls or r["truncated"]:
            continue
        call = h._extract_tool_calls(r["response"])
        expected = canonical(c.calls)
        if not call:
            continue
        total += len(call)
        a = tk.encode(c.prompt(h), add_special_tokens=False)
        z = tk.encode(r["response"], add_special_tokens=False)
        j = -1
        live = False
        ends = []
        for i, t in enumerate(z):
            if t == 151657:
                live = True
                j += 1
                start = i + 1
            if t == 151658:
                live = False
            if not live or t not in (EMPTY, FULL) or z[i - 2 : i] != [16370, 788]:
                continue
            msg = tk.decode(z[start:i])
            try:
                part = json.loads(msg + " {}}")
            except ValueError:
                continue
            if not isinstance(part, dict) or set(part) != {"name", "arguments"}:
                continue
            assert j >= 0 and part["name"] == call[j]["name"]
            assert (t == EMPTY) == (not call[j]["arguments"]) and j not in ends
            ends.append(j)
            probe = call.copy()
            probe[j] = part
            tool = next(f for f in c.tools if f["name"] == part["name"])
            required = bool(tool["parameters"].get("required", []))
            if t == EMPTY:
                kind = "already_empty" if r["status"] == "ok" else "other_empty"
            elif r["status"] == "ok":
                kind = "risk"
            elif canonical(probe) == expected:
                kind = "total_fix"
            elif canonical([part])[0] in expected:
                kind = "partial_fix"
            else:
                kind = "other"
            out.append((c.uid, j, kind, t, required, a + z[:i]))
    return total, sorted(out, key=lambda row: len(row[-1]))


def path(name):
    return WORK / f"blank-actual-{name}.pt"


@torch.inference_mode()
def collect(m, name):
    total, r = rows(name)
    p = path(name)
    assert not p.exists() and not (OUT / "LOCK.json").exists()
    d = fingerprint(m)
    xs = []
    ys = []

    def keep(mod, args):
        xs.append(args[0][:, -1].cpu().clone())

    slot = m.model.layers[27].post_attention_layernorm.register_forward_pre_hook(keep)
    t = perf_counter()
    try:
        with Stored(m, name).active() if name != "base" else nullcontext():
            variant = fingerprint(m)
            for j in range(0, len(r), 8):
                x = tensors([row[-1] for row in r[j : j + 8]], m.device)
                y = m(**x, use_cache=False, logits_to_keep=1).logits[:, 0]
                ys.append(measure(y, EMPTY).cpu())
                if j % 64 == 0:
                    print(name, j, len(r), round(perf_counter() - t, 1), flush=True)
    finally:
        slot.remove()
    assert fingerprint(m) == d
    y = torch.cat(ys)
    info = [line[:-1] for line in r]
    md = tracehash(r)
    torch.save(
        dict(mid=torch.cat(xs), decision=y, metadata=info, sha=md, model=variant),
        p.with_suffix(".tmp"),
    )
    p.with_suffix(".tmp").replace(p)
    qual = Counter(
        (k, req, int(y[i, 1]) == v) for i, (_, j, k, v, req) in enumerate(info)
    )
    result = dict(
        eligible=total,
        inspected=len(r),
        sha=md,
        cache_sha=digest(p),
        model=variant,
        groups=[
            dict(kind=k, mandatory=req, replay_same=s, n=n)
            for (k, req, s), n in qual.items()
        ],
    )
    save(OUT / f"blank-actual-{name}.json", result)
    print(total, len(r), qual, flush=True)


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--names", nargs="+", default=["base", "stage-send"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    m = None if a.check else model_at(device="cuda")
    for k in a.names:
        if a.check:
            n, records = rows(k)
            print(k, n, len(records), Counter(row[2] for row in records))
        else:
            collect(m, k)
