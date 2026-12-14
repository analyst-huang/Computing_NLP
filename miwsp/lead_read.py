"""Which writes predict the shift of the late gate after a transition word?

This is an observational *proposal* for an interchange test. The proposal
uses six development families (even index), leaving six more for the
within-development intervention. No entry of a weight edit comes from it.
The text variants are independent of all confirmation work.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack, contextmanager
from time import perf_counter
import hashlib
import json
import torch.nn.functional as F
from .common import model_at, OUT, save, tensors, torch
from .lead_text import stimuli, TAGS
from .suffix_screen import Stored
from .echo_turn import END
from .offtarget import measure
from .free import fingerprint
from .veto_pair import CELLS

DELTA = "stage-joinlimit"
OLD = "stage-denysafe"
PAIRS = {"token": (0, 1), "phrase": (0, 6)}
RANKING = [j for j in range(72) if j // 6 % 2 == 0]
TEST = [j for j in range(72) if j not in RANKING]
assert len(TEST) == len(RANKING) == 36


def stamp(rows):
    assert len({t[1]["service"] for t in rows}) == 12
    assert {rows[8 * j][1]["service"] for j in RANKING}.isdisjoint(
        {rows[8 * j][1]["service"] for j in TEST}
    )
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


@contextmanager
def active(m):
    old = Stored(m, OLD)
    new = Stored(m, DELTA)
    last = m.model.layers[-1].mlp
    with old.active():
        ref = last.gate_proj.weight.clone()
        previous = [w.clone() for w, _, _ in old.entries]
    with new.active():
        changed = [
            (b != w).sum().item()
            for b, (w, _, _) in zip(previous, new.entries, strict=True)
        ]
        assert sum(n != 0 for n in changed) == 2
        assert (last.gate_proj.weight != ref).any(
            1
        ).nonzero().flatten().tolist() == sorted(CELLS)
        yield ref


class Tail:
    """Keep every MLP and unembedding shape, and both actual BF16 gates."""

    def __init__(self, m, ref):
        self.m = m
        self.block = m.model.layers[-1]
        self.net = self.block.mlp
        self.norm = self.block.post_attention_layernorm
        self.ref = ref

    def measure(self, mid):
        self.mid = mid
        self.x = self.norm(mid)
        self.g = self.net.gate_proj(self.x)
        self.up = self.net.up_proj(self.x)
        self.g0 = F.linear(self.x, self.ref)[:, -1, CELLS]
        self.g1 = self.g[:, -1, CELLS].clone()
        self.delta = self.g1.float() - self.g0.float()
        assert torch.equal((self.g0.float() + self.delta).to(self.g), self.g1)
        return self

    def evaluate(self, replace=None):
        if replace is None:
            g = self.g
        else:
            assert replace.shape == self.g1.shape
            g = self.g.clone()
            g[:, -1, CELLS] = replace.to(g)
        mlp = self.net.down_proj(self.net.act_fn(g) * self.up)
        return self.m.lm_head(self.m.model.norm(self.mid + mlp)[:, -1:])[:, 0]

    def result(self, replace=None):
        return measure(self.evaluate(replace), END)


def direct(m, ref):
    last = m.model.layers[-1]
    read = last.mlp.gate_proj.weight[CELLS[0]].float() - ref[CELLS[0]].float()
    u = last.post_attention_layernorm.weight.float() * read
    sites = {}
    for i, b in enumerate(m.model.layers):
        parts = [(b.self_attn.o_proj, "a")]
        if i != 27:
            parts.append((b.mlp.down_proj, "d"))
        for module, kind in parts:
            sites[module] = (kind, i, module.weight.float().T @ u)

    def capture(seq):
        values = defaultdict(list)
        mid = []

        def hook(mod, args):
            kind, i, q = sites[mod]
            assert i == len(values[kind])
            v = q * args[0][:, -1].float()
            if kind == "a":
                v = v.reshape(len(v), 16, 128).sum(2)
            values[kind].append(v)

        with ExitStack() as scope:
            for mod in sites:
                scope.enter_context(mod.register_forward_pre_hook(hook))
            scope.enter_context(
                last.post_attention_layernorm.register_forward_pre_hook(
                    lambda mod, args: mid.append(args[0])
                )
            )
            y = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
        (h,) = mid
        norm = last.post_attention_layernorm
        rms = (h[:, -1].float().square().mean(1) + norm.variance_epsilon).sqrt()
        edges = {
            k: torch.stack(parts, 1) / rms[:, None, None] for k, parts in values.items()
        }
        e = m.model.embed_tokens(seq["input_ids"][:, -1]).float()
        estimate = (e @ u) / rms + sum(v.sum((1, 2)) for v in edges.values())
        return y, h, edges, estimate, rms

    return capture


def top(contributions):
    contrasts = {}
    for pair, (a, b) in PAIRS.items():
        raw = contributions[:, a] - contributions[:, b]
        means = raw[RANKING].mean(0)
        n = means.shape[1]
        vals, idxs = means.flatten().abs().topk(12)
        rows = []
        for j in idxs.tolist():
            layer, unit = divmod(j, n)
            values = raw[:, layer, unit]
            rows.append(
                dict(
                    layer=layer,
                    unit=unit,
                    propose=float(values[RANKING].mean()),
                    check=float(values[TEST].mean()),
                )
            )
        contrasts[pair] = rows
    return contrasts


def summary(data, comp):
    out = {}
    for i, k in enumerate(TAGS):
        spread = data["delta"][:, i, 0]
        u = data["actual"][:, i]
        v = data["previous"][:, i]
        out[k] = dict(
            delta=float(spread.mean()),
            sd=float(spread.std()),
            base_stop=int((v[:, 1] == END).sum()),
            new_stop=int((u[:, 1] == END).sum()),
            base_gap=float(v[:, 0].mean()),
            new_gap=float(u[:, 0].mean()),
        )
    contrasts = {}
    for pair, (a, b) in PAIRS.items():
        others = {}
        for k in (
            "delta",
            "estimate",
            "previous",
            "actual",
            "swap_" + pair,
            "gates_" + pair,
        ):
            x = data[k]
            d = x[:, a, 0] - x[:, b, 0]
            entry = dict(contrast=float(d.mean()), count=int((d < 0).sum()))
            if k not in ("delta", "estimate"):
                for j in (a, b):
                    ca = x[:, j, 1]
                    same = data["actual"][:, j, 1]
                    opp = data["actual"][:, b if j == a else a, 1]
                    entry[TAGS[j]] = dict(
                        stop=int((ca == END).sum()),
                        changed=int((ca != same).sum()),
                        opposite=int(((ca == opp) & (same != opp)).sum()),
                        flipped=int(((same == END) != (ca == END)).sum()),
                    )
            others[k] = entry
        contrasts[pair] = others
    error = data["estimate"][:, :, 0] - data["delta"][:, :, 0]
    return dict(
        groups=out,
        pairs=contrasts,
        ranking={k: top(v) for k, v in comp.items()},
        mae=float(error.abs().mean()),
        worst=float(error.abs().max()),
    )


@torch.inference_mode()
def run(m, limit):
    rows = stimuli()
    sid = stamp(rows)
    base = fingerprint(m)
    data = defaultdict(list)
    comp = defaultdict(list)
    start = perf_counter()
    with active(m) as ref:
        key = fingerprint(m)
        observer = direct(m, ref)
        for j in range(limit or 72):
            block = rows[8 * j : 8 * j + 8]
            seq = tensors([z for z, r in block], m.device)
            y, h, terms, q, rms = observer(seq)
            t = Tail(m, ref).measure(h)
            actual = t.evaluate()
            assert torch.equal(actual, y)
            previous = t.evaluate(t.g0)
            if j == 0:
                # Isolating the two last gates at the only queried
                # position must match re-running the old MLP in full.
                with old_gate(m, ref):
                    trial = m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                assert torch.equal(trial, previous)
            d = dict(
                actual=measure(actual, END),
                previous=measure(previous, END),
                delta=t.delta,
                estimate=q[:, None],
                rms=rms[:, None],
                gates=t.g1.float(),
            )
            for label, (a, b) in PAIRS.items():
                partner = torch.arange(len(y), device=m.device)
                partner[a], partner[b] = b, a
                d["swap_" + label] = t.result(t.g0.float() + t.delta[partner])
                d["gates_" + label] = t.result(t.g1[partner])
            for k, v in d.items():
                data[k].append(v.cpu())
            for k, v in terms.items():
                comp[k].append(v.cpu())
            if j % 12 == 0:
                print(j, len(rows), round(perf_counter() - start, 2), flush=True)
    assert base == fingerprint(m)
    if limit:
        return
    stats = summary(
        {k: torch.stack(v) for k, v in data.items()},
        {k: torch.stack(v) for k, v in comp.items()},
    )
    for k, v in stats["groups"].items():
        print(k, v)
    save(
        OUT / ("lead-read-" + m.device.type + ".json"),
        dict(
            summary=stats,
            inputs=sid,
            model=key,
            ranking=RANKING,
            test=TEST,
            values={k: torch.stack(v).tolist() for k, v in data.items()},
        ),
    )


@contextmanager
def old_gate(m, ref):
    w = m.model.layers[-1].mlp.gate_proj.weight
    prev = w.clone()
    try:
        w.copy_(ref)
        yield
    finally:
        w.copy_(prev)


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    p = ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int)
    a = p.parse_args()
    run(model_at(device=a.device), a.limit)
