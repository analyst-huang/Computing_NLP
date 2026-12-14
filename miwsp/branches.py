"""Which fixed weights move the first divergent choice in a free reply?

Only independent confirmation data. Compare strict wins and losses. Work
at the shared prefix of two *observed* free decodes. Replaying with an
uncached prefix can change BF16 order. Report the failures and require
both top-1 identities before crediting an intervention. No search here.

For each component, show its isolated effect, its removal from the full
program and its exact order-averaged marginal effect on the logit gap.
Components can share one layer. Activate only disjoint parameter regions.
Also localize the effect of *all* components to the deciding position or
the preceding history. Neither test alters a free run.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import hashlib, json
from math import comb
from time import perf_counter
import numpy as np
from .common import OUT, RELEASE, save, model_at, torch, tensors
from .free import cases, probe_path, fingerprint
from .emitted import verify as verify_decode
from .summary import rows, get
from .stimuli import resources
from .physical import input_at, unit
from .suffix_screen import suffix
from .role_trace import intervene
from .weights import read, patched
from .release_program import intervals, configuration


def diverge(a, b):
    for i, (u, v) in enumerate(zip(a, b)):
        if u != v:
            return i, u, v
    raise ValueError("Different outcomes but no divergent token")


def shapley(v, n):
    """All 2**n subset values. The last dimension indexes cases."""
    assert v.shape[0] == 2**n
    result = []
    for bit in range(n):
        k = 1 << bit
        y = np.zeros(v.shape[1:], dtype=np.float64)
        for mask in range(1 << n):
            if mask & k:
                continue
            w = 1 / (n * comb(n - 1, mask.bit_count()))
            y += (v[mask | k] - v[mask]) * w
        result.append(y)
    phi = np.stack(result)
    np.testing.assert_allclose(phi.sum(0), v[-1] - v[0], atol=1e-8, rtol=1e-9)
    return phi


def subsets(mask):
    """Subsets in ascending, original-bit order, including the empty one."""
    assert mask >= 0
    sub = 0
    while True:
        yield sub
        if sub == mask:
            return
        sub = (sub - mask) & mask


def responses(label, panel, device):
    raw = list(
        map(json.loads, probe_path(label, panel, device).read_text().splitlines())
    )
    data = rows(label, panel, device)
    ids = verify_decode(device, label, panel, raw)
    f = get(OUT / f"free-{device}-{label}--{panel}.json")
    assert hashlib.sha256(json.dumps(ids).encode()).hexdigest() == f["tokens_sha256"]
    return data, ids


def requests(panel, device):
    tk, fmt = resources()
    a, ori = responses("base", panel, device)
    b, new = responses("mi", panel, device)
    out = []
    for first, second, x, y, c in zip(a, b, ori, new, cases(panel), strict=True):
        assert c.uid == first.uid == second.uid
        if first.ok == second.ok:
            continue
        i, old, updated = diverge(x, y)
        assert x[:i] == y[:i]
        ids = tk.encode(c.prompt(fmt), add_special_tokens=False) + x[:i]
        item = dict(
            before=first.state,
            after=second.state,
            win=second.ok,
            uid=c.uid,
            group=c.group,
            family=c.family,
            step=i,
            old=old,
            updated=updated,
            prompt=len(ids) - i,
        )
        out.append((ids, item))
    return sorted(out, key=lambda x: len(x[0]))


class Program:
    def __init__(self, m, groups):
        self.model = m
        self.tags = list(groups)
        self.parts = []
        ops = [p for g in groups.values() for p in g]
        intervals(ops)
        self.start = min(p.layer for p in ops)
        self.modules = {}
        for layer in sorted(set(p.layer for p in ops)):
            # A V slice and an MLP replacement can coexist in a block.
            # They require separate pre-edit modules at the same position.
            buckets = defaultdict(list)
            for p in ops:
                if p.layer == layer:
                    buckets[p.op if p.op in ("v", "q", "o") else "mlp"].append(p)
            for subset in buckets.values():
                site = unit(m, layer, subset)
                assert site not in self.modules
                self.modules[site] = deepcopy(site)
        for name, subset in groups.items():
            entries = []
            for target, part in intervals(subset).items():
                w = m.get_parameter(target)
                x = patched(w, target, subset).to(w)
                for box in part:
                    entries.append((w[box], w[box].clone(), x[box].clone()))
            self.parts.append(entries)
        self.all = (1 << len(groups)) - 1
        self.tail = sum(
            1 << i
            for i, ops in enumerate(groups.values())
            if ops
            and all(
                p.layer == len(m.model.layers) - 1 and p.op in ("gate", "up", "down")
                for p in ops
            )
        )

    @contextmanager
    def changed(self, mask):
        entries = [s for j, g in enumerate(self.parts) if mask & (1 << j) for s in g]
        try:
            for w, old, new in entries:
                w.copy_(new)
            yield
        finally:
            for w, old, new in entries:
                w.copy_(old)

    def routing(self, choice):
        # Re-evaluate on *whatever* activation enters this module, avoiding
        # the side effect of replacing other, unedited computational paths.
        def swap(module, args, y):
            old = self.modules[module](*args)
            if choice == "revert":
                return old
            if choice == "earlier":
                t = y.clone()
                t[:, -1] = old[:, -1]
            elif choice == "last":
                t = old.clone()
                t[:, -1] = y[:, -1]
            else:
                raise ValueError(choice)
            return t

        return intervene([(k, swap) for k in self.modules])

    def check(self, seq, full=False):
        layer = self.model.model.layers[self.start]
        source, ref = input_at(self.model, seq, [layer])
        assert torch.equal(suffix(self.model, self.start, ref), source)
        yield "0", source
        for mask in range(1, self.all + 1):
            with self.changed(mask):
                z = suffix(self.model, self.start, ref)
                if mask == self.all and full:
                    direct = self.model(
                        **seq, use_cache=False, logits_to_keep=1
                    ).logits[:, 0]
                    assert torch.equal(direct, z)
                yield str(mask), z
                if mask == self.all:
                    for mode in ("last", "earlier", "revert"):
                        with self.routing(mode):
                            q = suffix(self.model, self.start, ref)
                        if mode == "revert":
                            assert torch.equal(q, source)
                        yield mode, q

    def fast_check(self, seq, full=False):
        """Factor the same 2**n physical replays at the last attention output.
        Never slice or repack the residual before the final norm. The MLP
        and the unembedding retain their full original GEMM shapes.
        """
        m = self.model
        layers = m.model.layers
        last = layers[-1]
        source, ref = input_at(m, seq, [layers[self.start]])
        for early in subsets(self.all ^ self.tail):
            with self.changed(early):
                states = []
                handle = last.post_attention_layernorm.register_forward_pre_hook(
                    lambda mod, args: states.append(args[0])
                )
                try:
                    original = suffix(m, self.start, ref)
                finally:
                    handle.remove()
                (mid,) = states
                if early == 0:
                    assert torch.equal(original, source)
                for late in subsets(self.tail):
                    mask = early | late
                    with self.changed(late):
                        residual = mid + last.mlp(last.post_attention_layernorm(mid))
                        scores = m.lm_head(m.model.norm(residual)[:, -1:])[:, 0]
                        if not late:
                            assert torch.equal(original, scores)
                        if mask == self.all:
                            assert torch.equal(suffix(m, self.start, ref), scores)
                            if full:
                                direct = m(
                                    **seq, use_cache=False, logits_to_keep=1
                                ).logits[:, 0]
                                assert torch.equal(direct, scores)
                        yield str(mask), scores
                        if mask == self.all:
                            for mode in ("last", "earlier", "revert"):
                                with self.routing(mode):
                                    q = suffix(m, self.start, ref)
                                if mode == "revert":
                                    assert torch.equal(q, source)
                                yield mode, q


def inspect(prog, requests_, step=8):
    m = prog.model
    vals = defaultdict(list)
    start = perf_counter()
    for i in range(0, len(requests_), step):
        batch = requests_[i : i + step]
        seq = tensors([x for x, q in batch], m.device)
        ix = torch.arange(len(batch), device=m.device)
        old = torch.tensor([t["old"] for x, t in batch], device=m.device)
        new = torch.tensor([t["updated"] for x, t in batch], device=m.device)
        for k, z in prog.fast_check(seq, not i):
            a = torch.stack(
                (z.argmax(1).float(), z[ix, new].float() - z[ix, old].float()), 1
            )
            vals[k].append(a.cpu())
        if i % 64 == 0:
            print(i, len(requests_), round(perf_counter() - start, 1), flush=True)
    return {k: torch.cat(v).double().numpy() for k, v in vals.items()}


def analyze(tags, rows_, v):
    n = len(tags)
    end = str((1 << n) - 1)
    before = v["0"][:, 0]
    after = v[end][:, 0]
    right = (before == [q["old"] for q in rows_]) & (
        after == [q["updated"] for q in rows_]
    )
    pcs = shapley(np.stack([v[str(j)][:, 1] for j in range(1 << n)]), n)
    labels = defaultdict(list)
    for i, t in enumerate(rows_):
        t["matches"] = bool(right[i])
        t["allocation"] = dict(zip(tags, pcs[:, i].tolist()))
        order = "win" if t["win"] else "loss"
        labels["all"].append(i)
        labels[order].append(i)
        labels[order + ("_opening" if not t["step"] else "_later")].append(i)
    result = {}
    for label, idx in labels.items():
        take = [j for j in idx if right[j]]
        aggregate = dict(n=len(idx), matched=len(take))
        if take:
            scores = {}

            def recovered(key):
                return int((v[key][take, 0] == after[take]).sum())

            for i, k in enumerate(tags):
                bit = 1 << i
                scores[k] = dict(
                    alone=recovered(str(bit)),
                    without_preserved=recovered(str(int(end) - bit)),
                    without_reverted=int(
                        (v[str(int(end) - bit)][take, 0] == before[take]).sum()
                    ),
                    mean=float(pcs[i, take].mean()),
                    absolute=float(np.abs(pcs[i, take]).mean()),
                    lead=int((pcs[:, take].argmax(0) == i).sum()),
                    opposed=int((pcs[i, take] < 0).sum()),
                )
            aggregate.update(
                last=recovered("last"),
                earlier=recovered("earlier"),
                by_component=scores,
                gap=float((v[end][take, 1] - v["0"][take, 1]).mean()),
            )
        result[label] = aggregate
    return result


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="+")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    from .freeze import verify

    verify()
    m = model_at(device=a.device)
    base = fingerprint(m)
    registry = get(RELEASE / "compiled.json")
    assert base == registry["original"]
    groups = {name: read(RELEASE / name) for name in configuration()["components"]}
    prog = Program(m, groups)
    with prog.changed(prog.all):
        assert fingerprint(m) == registry["variants"]["mi"]["sha256"]
    for panel in a.panels:
        gathered = requests(panel, a.device)
        rows_ = [r for ids, r in gathered]
        values = inspect(prog, gathered)
        stats = analyze(prog.tags, rows_, values) if rows_ else {}
        assert fingerprint(m) == base
        record = dict(
            panel=panel,
            tags=prog.tags,
            n=len(rows_),
            summary=stats,
            items=rows_,
            score_order=["argmax", "new_minus_previous"],
            scores={k: v.tolist() for k, v in values.items()},
        )
        save(OUT / f"branches-{a.device}-{panel}.json", record)
        print(panel, len(rows_), stats.get("all"), flush=True)
    verify()


if __name__ == "__main__":
    main()
