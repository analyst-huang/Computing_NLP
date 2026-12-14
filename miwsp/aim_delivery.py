"""Physical edit at every input vs just the quote, earlier tokens, or one head.

Patch the pre-q_norm output of layer 21. The directly edited weights
operate at every position. For necessity and sufficiency tests restore
any rows whose output should have come from the original. Include a full
reversal, plus exact comparison of the entire logits for the first batch.
"""

from argparse import ArgumentParser
from time import perf_counter
from collections import defaultdict
from .common import model_at, torch, save, OUT, WORK, tensors
from .aim_screen import examples, metrics, brief, PANELS
from .aim_edit import L, PAIR
from .free import fingerprint
from .suffix_screen import Stored, suffix
from .physical import input_at
from .weights import read


def arms():
    yield "last", True, PAIR
    yield "earlier", False, ()
    for sub in [(h,) for h in PAIR] + [(0, 1), (12, 13), (1, 13), (1, 12, 13)]:
        k = "_".join(map(str, sub))
        yield "only_" + k, True, sub
        yield "restore_" + k, False, tuple(j for j in PAIR if j not in sub)
    yield "undo", True, ()


def patch(old, new, clean, keep):
    shape = new.shape
    z = new.clone() if not clean else old.clone()
    z[:, -1] = old[:, -1]
    if keep:
        r = z.view(*shape[:-1], 16, 128)
        u = new.view_as(r)
        r[:, -1, list(keep)] = u[:, -1, list(keep)]
    return z


def check(m, program, panel):
    rows = examples(panel)
    layer = m.model.layers[L]
    q = layer.self_attn.q_proj
    states = defaultdict(list)
    t = perf_counter()
    for j in range(0, len(rows), 8):
        grp = rows[j : j + 8]
        target = torch.tensor([x[3] for x in grp], device=m.device)
        seq = tensors([x[2] for x in grp], m.device)
        base, cache = input_at(m, seq, [layer, q])
        assert torch.equal(suffix(m, L, cache), base)
        states["base"].append(metrics(base, target).cpu())
        with program.active():
            changed = suffix(m, L, cache)
            if not j:
                assert torch.equal(
                    m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0], changed
                )
            states["all"].append(metrics(changed, target).cpu())
            for name, clean, keep in arms():

                def restore(module, args, y):
                    return patch(cache[q], y, clean, keep)

                handle = q.register_forward_hook(restore)
                try:
                    z = suffix(m, L, cache)
                finally:
                    handle.remove()
                if name == "undo":
                    assert torch.equal(z, base)
                states[name].append(metrics(z, target).cpu())
        if j % 64 == 0:
            print(panel, j, len(rows), round(perf_counter() - t, 1), flush=True)
    obs = {k: torch.cat(l) for k, l in states.items()}
    result = {k: brief(z, obs["base"], rows) for k, z in obs.items()}
    print(
        panel,
        [(n, r["all"]["ok"], r["all"]["loss"]) for n, r in result.items()],
        flush=True,
    )
    return dict(
        n=len(rows),
        full_identity=8,
        undo_all=True,
        arms=program.meta,
        ids=[r[0] for r in rows],
        scores=result,
        actual={k: v.tolist() for k, v in obs.items()},
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("program")
    ap.add_argument("panels", nargs="+", choices=PANELS)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = model_at(device=a.device)
    original = fingerprint(m)
    ops = read(WORK / "plans" / a.program)
    assert {(o.op, o.layer) for o in ops} == {("q", 21)}
    active = {j // 128 for o in ops for j in range(o.region[0].start, o.region[0].stop)}
    assert active <= set(PAIR)
    option = Stored(m, a.program)
    for p in a.panels:
        data = check(m, option, p)
        assert fingerprint(m) == original
        save(OUT / f"aim-delivery-{a.device}-{a.program}-{p}.json", data)


if __name__ == "__main__":
    main()
