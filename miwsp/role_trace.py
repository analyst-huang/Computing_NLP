"""Full-sequence causal tests with four separate literal changes.

Send the original context through the installed model at every position.
Exchange *only* the preactivation of four stored units on the last
decision token. The donor changes just one user or tool-result token.
Changing the proposed argument may change later text but should leave the
decision intact. Original and edited replays each have a whole-logit check.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
import time
from .common import OUT, WORK, save, model_at, torch, tensors
from .weights import read
from .physical import input_at
from .suffix_screen import requests, suffix, Stored
from .free import fingerprint
from .role import MOVES, factors
from .four_path import decompose, H
from .offtarget import measure


def swaps(g, u):
    x = decompose(g)
    j = torch.arange(len(x))
    assert len(j) == 16
    yield "self", g, u
    for name, mask in {
        **MOVES,
        "reverse_literals": MOVES["observed"] ^ MOVES["tested"],
        "cue_result": MOVES["cue"] ^ MOVES["observed"],
    }.items():
        donor = j ^ mask
        z = x[donor]
        for key, idx, up in (
            ("P", [0], False),
            ("E", [], True),
            ("EP", [0], True),
            ("where", [1, 2], False),
            ("all", [0, 1, 2, 3], True),
        ):
            y = x.clone()
            y[:, idx] = z[:, idx]
            yield name + "_" + key, (y @ H).to(g), (u[donor] if up else u)
    for k, key in enumerate("PTBR"):
        y = x.clone()
        y[:, k] = 0
        yield "zero_" + key, (y @ H).to(g), u
    yield "zero_E", g, torch.zeros_like(u)


def bank_swaps(g, u):
    if g.shape[1] == 4:
        yield from swaps(g, u)
        return
    assert g.shape[1] == 8
    left, right = [
        {k: (a, b) for k, a, b in swaps(gi, ui)}
        for gi, ui in zip(g.chunk(2, 1), u.chunk(2, 1))
    ]
    assert left.keys() == right.keys()
    for key in left:
        a, b = left[key]
        c, d = right[key]
        yield key, torch.cat([a, c], 1), torch.cat([b, d], 1)
        if key in (
            "zero_E",
            "zero_T",
            "cue_P",
            "observed_E",
            "tested_E",
            "proposed_E",
            "proposed_all",
            "proposed_where",
        ):
            yield "left_" + key, torch.cat([a, g[:, 4:]], 1), torch.cat(
                [b, u[:, 4:]], 1
            )
            yield "right_" + key, torch.cat([g[:, :4], c], 1), torch.cat(
                [u[:, :4], d], 1
            )


@contextmanager
def intervene(sites):
    handles = []
    try:
        for module, func in sites:
            handles.append(module.register_forward_hook(func))
        yield
    finally:
        for h in handles:
            h.remove()


def measures(output, z):
    score = output[:, 0]
    prompt = output[:, 1].eq(151657)
    good = prompt == (z["D"] > 0)
    return dict(
        n=len(output),
        ok=int(good.sum()),
        calls=int(prompt.sum()),
        moments={k: float((score * v).mean()) for k, v in z.items()},
    )


def report(t, z):
    result = {}
    og = t["original"][:, 1].eq(151657)
    after = t["edit"][:, 1].eq(151657)
    y = z["D"] > 0
    for key, p in t.items():
        r = measures(p, z)
        a = p[:, 1].eq(151657)
        r.update(
            win=int(((a == y) & (og != y)).sum()),
            loss=int(((a != y) & (og == y)).sum()),
            flips=int((a != after).sum()),
            shift=float((p[:, 0] - t["edit"][:, 0]).abs().mean()),
            by_order=[int((b == c).sum()) for b, c in zip(a.chunk(2), y.chunk(2))],
            conflict=int(((a == y) & (z["share"] < 0)).sum()),
        )
        if "_" in key:
            source = key.rsplit("_", 1)[0]
            if source in MOVES:
                donor = torch.arange(len(y)) ^ MOVES[source]
                r.update(
                    agrees_donor=int((a == after[donor]).sum()),
                    matches_donor_task=int((a == y[donor]).sum()),
                )
        result[key] = r
    return result


def evaluate(m, name, quick=False):
    data, ids, go, target = requests("role")
    rows = read(WORK / "plans" / name)
    which = [v.row for v in rows if v.op == "gate"]
    assert (
        {o.layer for o in rows} == {17}
        and len(which) in (4, 8)
        and len(set(which)) == len(which)
    )
    a = Stored(m, name)
    z = factors(len(data))
    assert torch.equal(z["D"] > 0, go)
    layer = m.model.layers[17]
    mlp = layer.mlp
    start = time.perf_counter()
    table = defaultdict(list)
    codes = []
    for offset in range(0, len(data), 16):
        seq = tensors(ids[offset : offset + 16], m.device)
        assert seq["attention_mask"].all()
        original, ref = input_at(m, seq, [layer, mlp])
        assert torch.equal(suffix(m, 17, ref), original)
        table["original"].append(measure(original, target).cpu())
        with a.active():
            seen = {}

            def capture(module, args, y):
                if module is mlp:
                    seen["installed"] = y
                else:
                    seen[module] = y[:, -1, which].cpu()

            with intervene([(m1, capture) for m1 in (mlp, mlp.gate_proj, mlp.up_proj)]):
                edit = suffix(m, 17, ref)
            if offset == 0:
                assert torch.equal(
                    m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0], edit
                )
            table["edit"].append(measure(edit, target).cpu())
            for key in ("only_last", "except_last", "restore"):

                def swap_output(module, args, y):
                    if key == "restore":
                        return ref[mlp]
                    if key == "only_last":
                        a = ref[mlp].clone()
                        a[:, -1] = y[:, -1]
                        return a
                    v = y.clone()
                    v[:, -1] = ref[mlp][:, -1]
                    return v

                with intervene([(mlp, swap_output)]):
                    r = suffix(m, 17, ref)
                if key == "restore":
                    assert torch.equal(r, original)
                table[key].append(measure(r, target).cpu())
            g, u = seen[mlp.gate_proj], seen[mlp.up_proj]
            codes.append(
                torch.cat(
                    [
                        torch.cat([decompose(gi), ui.float()], dim=1)
                        for gi, ui in zip(g.split(4, 1), u.split(4, 1))
                    ],
                    dim=1,
                )
            )
            for key, gv, uv in bank_swaps(g, u):

                def transplant(mod, _, y):
                    t = y.clone()
                    t[:, -1, which] = (gv if mod is mlp.gate_proj else uv).to(y)
                    return t

                with intervene(
                    [(mlp.gate_proj, transplant), (mlp.up_proj, transplant)]
                ):
                    answer = suffix(m, 17, ref)
                if key == "self":
                    assert torch.equal(answer, edit)
                table[key].append(measure(answer, target).cpu())
        if offset % 64 == 0:
            print(
                name,
                offset,
                len(data),
                round(time.perf_counter() - start, 1),
                flush=True,
            )
        ref.clear()
        seen.clear()
        if quick:
            return
    t = {k: torch.cat(v) for k, v in table.items()}
    code = torch.cat(codes)

    def moments(t):
        return dict(
            E={k: float((t[:, 4:].mean(-1) * v).mean()) for k, v in z.items()},
            P={k: float((t[:, 0] * v).mean()) for k, v in z.items()},
        )

    parts = [moments(t) for t in code.split(8, 1)]
    x, y = parts[-1]["E"], parts[-1]["P"]
    return dict(
        name=name,
        meta=a.meta,
        moves=MOVES,
        device=str(m.device),
        cells=which,
        batch=16,
        base_logits_recovered=True,
        edited_logits_recovered=True,
        full_replay_identity=16,
        e_moment=x,
        p_moment=y,
        **({"bank_moments": parts} if len(parts) > 1 else {}),
        readings=code.tolist(),
        scores=report(t, z),
        actual={k: v.tolist() for k, v in t.items()},
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    m = model_at(device=args.device)
    base = fingerprint(m)
    for tag in args.names:
        result = evaluate(m, tag, args.quick)
        assert fingerprint(m) == base
        if not args.quick:
            save(OUT / f"role-trace-{tag}-{args.device}.json", result)
            print(tag, {k: v["ok"] for k, v in result["scores"].items()}, flush=True)


if __name__ == "__main__":
    main()
