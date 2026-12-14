"""Reproduce released factors from the base model and hand-written inputs alone.

No benchmark, external probe corpus, diagnostic predictions, gradient, or
adapter is needed. Use the supplied patch directly for CPU-only reconstruction.
"""

import argparse
from pathlib import Path
from .probe import WORK, torch, load_model
from .anchors import panel_frames
from .scope import inspect, mask
from .context import rank_factors, centroids, orthogonal
from .boundary import guard_factors
from .checkpoint import read_patch, digest


def observe(cached=False):
    names = ("syntax_design", "syntax_empty_design", "slot_design", "wait_design")
    if cached:
        return [
            torch.load(WORK / f"scope-{name}.pt", weights_only=True, map_location="cpu")
            for name in names
        ]
    model, tok = load_model()
    return [inspect(model, panel_frames(name, tok), tok, capture_layers=(16, 20)) for name in names]


def empty_factors(core, optional):
    """Two contrasts on the *first* arguments token, using design stimuli."""
    c = centroids(core)
    z, x = optional["z20"].float(), optional["res20"].float()
    yes, no = mask(optional, "empty"), mask(optional, "nonempty")
    m = z[yes].mean(0)
    a = x[yes].mean(0) - x[no].mean(0)
    controls = [
        core["z20"][c[k]].float().mean(0)
        for k in (
            "nonempty",
            "name",
            "literal",
            "key",
            "close",
            "comma",
            "yes",
            "chat",
            "tag",
            "more",
            "stop",
        )
    ]
    controls.append(z[no].mean(0))
    dense = orthogonal(m, controls)
    dense /= dense @ m
    support = dense.abs().topk(128).indices
    v = torch.zeros_like(dense)
    v[support] = orthogonal(m[support], [x[support] for x in controls])
    return a, v / (v @ m)


def derive(core, optional, slots, waiting):
    bank = {
        "mismatch.16.c128": rank_factors(core, 16, "mismatch", 128),
        "omit.20.c128": rank_factors(core, 20, "omit", 128),
        "empty.20.c128": empty_factors(core, optional),
        "next.16.c64": rank_factors(core, 16, "next", 64),
    }
    bank, _ = guard_factors(core, optional, slots, bank)
    from .disjoint import CLEAN, separate

    bank[CLEAN] = separate(core, optional, slots, bank)
    for k, (a, b) in list(bank.items()):
        if not k.endswith(".random"):
            index = torch.randperm(a.numel(), generator=torch.Generator().manual_seed(31919))
            bank[k + ".random"] = a[index], b
    # Restore the original panel that preceded the extra separator check.
    from .neurons import vectors, original
    from .logic import unit

    keep = ~mask(core, "endname")
    first = {
        k: (v[keep] if torch.is_tensor(v) else [s for s, ok in zip(v, keep) if ok])
        for k, v in core.items()
    }
    for layer in (16, 20):
        _, directions, _ = vectors(first, waiting, waiting, layer)
        for method, vec in directions.items():
            bank[f"unit_{method}.{layer}"] = (vec, torch.ones(1))
    for layer, kind in ((16, "open"), (20, "close"), (20, "empty")):
        gamma = original(layer, "post_attention_layernorm")
        for part, vec in unit(core, optional, slots, gamma, kind, layer).items():
            bank[f"logic_{kind}_{part}.{layer}"] = (vec, torch.ones(1))
    for name, (a, b) in list(bank.items()):
        if name.startswith("unit_") or name.startswith("logic_"):
            generator = torch.Generator().manual_seed(31919)
            bank[name + ".random"] = a[torch.randperm(a.numel(), generator=generator)], b
    return bank


def check(bank, expected):
    for name, (a, b) in expected.items():
        observed = bank[name]
        for side, x, y in zip(("write", "read"), observed, [a, b], strict=True):
            if digest(x) != digest(y):
                raise ValueError(f"{name}, {side} mismatch: max gap {float((x-y).abs().max())}")
        print(name, "matches write and read digests")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("patch", nargs="*", type=Path)
    ap.add_argument(
        "--cached", action="store_true", help="Reuse design observations from a study run"
    )
    ap.add_argument("--save", type=Path, help="Optional fresh file for regenerated factors")
    args = ap.parse_args()
    torch.set_num_threads(2)
    bank = derive(*observe(args.cached))
    for folder in args.patch:
        specs, expected = read_patch(folder)
        for op in specs:
            if op["op"] == "replace":
                from .logic import select_native

                idx = (
                    0
                    if op["name"].startswith("unit_")
                    else (2 if op["name"].startswith("logic_empty_") else 1)
                )
                assert op["column"] == select_native(op["layer"], 3)[idx]
        check(bank, expected)
    if not args.patch and args.cached:
        source = torch.load(WORK / "logic.pt", weights_only=True, map_location="cpu")
        check(bank, {k: source[k] for k in bank if k in source})
    if args.save:
        with args.save.open("xb") as stream:
            torch.save(bank, stream)
