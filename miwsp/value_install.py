"""Localize the effect of the stored V edit, without changing inference.

Use the full, installed BF16 V projection. Restore subsets of its actual
source positions, one shared-output head, or just four incoming up values.
Test the complementary transplant in the other direction. Include the
V edit in isolation and the same signed and unsigned control arms.
"""

from argparse import ArgumentParser
from time import perf_counter
from collections import defaultdict
from .common import OUT, WORK, save, torch, model_at, tensors
from .role import MOVES, factors
from .role_trace import report, intervene
from .offset_writers import CELLS, I, STAGE
from .suffix_screen import suffix, Stored, requests
from .physical import input_at
from .free import fingerprint
from .offtarget import measure
from .weights import read
from .staging import compare

ARM = "stage-vaaf"
V = "stage-vfull"
CONTROLS = [
    "stage-vneg",
    "stage-vreadflip",
    "stage-vwriteflip",
    "stage-vaah",
    "stage-vaan",
    "stage-vabf",
    "stage-vpairh",
    "stage-vreadstrong",
    "stage-mulold200",
    "stage-mulheads200",
]


def capture(m, layer, ref, set_v=None, set_o=None, set_up=None):
    saved = {}
    attn = layer.self_attn

    def vhook(mod, args, y):
        saved["v"] = y
        return set_v if set_v is not None else y

    def ohook(mod, args):
        h = args[0]
        if set_o is not None:
            h = h.clone()
            h[:, -1, :256] = set_o
        saved["o"] = h[:, -1, :256].clone()
        return (h,)

    def uphook(mod, args, y):
        if set_up is not None:
            y = y.clone()
            y[:, -1, CELLS] = set_up
        saved["u"] = y[:, -1, CELLS].clone()
        return y

    handle = attn.o_proj.register_forward_pre_hook(ohook)
    try:
        with intervene([(attn.v_proj, vhook), (layer.mlp.up_proj, uphook)]):
            z = suffix(m, I, ref)
    finally:
        handle.remove()
    return z, saved


def clock(start):
    return round(perf_counter() - start, 2)


def swaps(b, e, start):
    old = b["v"]
    new = e["v"]
    assert torch.equal(old[..., 128:], new[..., 128:])
    assert (old[..., :128] != new[..., :128]).any()
    index = torch.arange(old.size(1), device=old.device) - start
    yield "remove_all", dict(set_v=old)
    for name, test in dict(
        result=index == 0,
        next=index == 1,
        both=(index == 0) | (index == 1),
        both_and_7=(index == 0) | (index == 1) | (index == 7),
        seventh=index == 7,
        second=index == 2,
        post=index >= 0,
        before=index < 0,
        after=index > 1,
        last=index == index[-1],
    ).items():
        yield "only_" + name, dict(set_v=torch.where(test[None, :, None], new, old))
        if name in ("both", "next", "result", "both_and_7"):
            yield "without_" + name, dict(
                set_v=torch.where(test[None, :, None], old, new)
            )
    for name, chosen in [
        ("h1", slice(128, 256)),
        ("h0", slice(0, 128)),
        ("pair", slice(None)),
    ]:
        z = e["o"].clone()
        z[:, chosen] = b["o"][:, chosen]
        yield "restore_" + name, dict(set_o=z)
    yield "restore_rows", dict(set_up=b["u"])


@torch.inference_mode()
def study(m, device):
    data, ids, active, y = requests("role")
    source = lambda k: read(WORK / "plans" / k)
    compare(source(STAGE) + source(V), source(ARM))
    stored = {tag: Stored(m, tag) for tag in [STAGE, V, ARM, *CONTROLS]}
    layer = m.model.layers[I]
    table = defaultdict(list)
    raw = defaultdict(list)
    now = perf_counter()
    for j in range(0, len(data), 16):
        seq = tensors(ids[j : j + 16], device)
        tok = seq["input_ids"]
        assert seq["attention_mask"].all()
        diff = tok != tok[torch.arange(16) ^ MOVES["observed"]]
        assert (diff == diff[:1]).all() and diff.sum() == 16
        first = int(diff[0].int().argmax())
        assert tok.size(1) - first == 12
        z, ref = input_at(m, seq, [layer])
        table["original"].append(measure(z, y).cpu())

        def run(key, **kw):
            z, state = capture(m, layer, ref, **kw)
            table[key].append(measure(z, y).cpu())
            if key != V:
                raw[key].append((state["u"].cpu().float() / 4).mean(1))
            return z, state

        with stored[STAGE].active():
            previous, old = run("edit")
            if j == 0:
                assert torch.equal(
                    previous, m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                )
        with stored[ARM].active():
            new, full = run("both_weights")
            if j == 0:
                assert torch.equal(
                    new, m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                )
            for key, kw in swaps(old, full, first):
                outcome, _ = run(key, **kw)
                if key == "remove_all":
                    assert torch.equal(outcome, previous)
        with stored[STAGE].active():
            selfcheck, _ = run("transfer_all", set_v=full["v"])
            assert torch.equal(selfcheck, new)
            for name, chosen in [
                ("h1", slice(128, 256)),
                ("h0", slice(0, 128)),
                ("pair", slice(None)),
            ]:
                z = old["o"].clone()
                z[:, chosen] = full["o"][:, chosen]
                run("transfer_" + name, set_o=z)
            run("transfer_rows", set_up=full["u"])
        for tag in (V, *CONTROLS):
            with stored[tag].active():
                run(tag)
        if j % 48 == 0:
            print(j, len(table), clock(now), flush=True)
    obs = {k: torch.cat(v) for k, v in table.items()}
    signals = {k: torch.cat(v) for k, v in raw.items()}
    expected = factors(len(data))
    assert torch.equal(active, expected["D"] > 0)
    scores = report(obs, expected)
    after = obs["both_weights"][:, 1] == y
    orig = obs["edit"][:, 1] == y
    moved = after != orig
    for k, v in signals.items():
        a = obs[k][:, 1] == y
        scores[k].update(
            lv=float((v * expected["E"]).mean()),
            wrong_sign=int((v * expected["E"] < 0).sum()),
            matches_full_flips=int((moved & (a == after)).sum()),
            other_flips=int((~moved & (a != after)).sum()),
        )
    save(
        OUT / f"value-install-{device}.json",
        dict(
            identical_whole=True,
            full_recovery=True,
            scores=scores,
            logits={k: v.tolist() for k, v in obs.items()},
            reads={k: v.tolist() for k, v in signals.items()},
        ),
    )
    print([(k, z["ok"], z["flips"]) for k, z in scores.items()])


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = model_at(device=a.device)
    f = fingerprint(m)
    study(m, a.device)
    assert f == fingerprint(m)
