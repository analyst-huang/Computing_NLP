"""Post-lock test of which mention supplies an object ID if a call starts.

Do not equate the effect on a tool tag with the source of its arguments.
Intervene on one digit in either of two aligned slots and compare the
conditional distribution of that digit. Contradictory histories and forced
prefixes are diagnostics. None is assigned a behavioral score.
"""

from argparse import ArgumentParser
from hashlib import sha256
from contextlib import ExitStack
from collections import defaultdict
from copy import deepcopy
import json
from .common import OUT, RELEASE, model_at, torch, resources, tensors
from .free import fingerprint, choice, probe_path
from .summary import get
from .branches import responses
from .freeze import verify
from .confirm import setup, confirmation, N
from .receipt import SOURCE, put
from .physical import input_at
from .suffix_screen import suffix

SEED = list(range(8))
CHECK = list(range(8, N))
SOURCES = {"user": 2, "history": 1}
ARMS = ["base", "mi"]
TOKEN_PAIR = ("1", "6")
HEADS = 16
WIDTH = 128


def align(ids, p):
    assert len(ids) == 4 and len(set(map(len, ids))) == 1
    assert len(set(tuple(r) for r in ids)) == 4
    pos = {}
    for k, mask in SOURCES.items():
        pairs = [
            j for j, (a, b) in enumerate(zip(ids[0], ids[mask], strict=True)) if a != b
        ]
        assert len(pairs) == 1
        j = pairs[0]
        assert all(r[j] == p[int(bool(i & mask))] for i, r in enumerate(ids))
        pos[k] = j
    assert pos["history"] > pos["user"]
    assert all(
        len(set(t)) == 1
        for j, t in enumerate(zip(*ids, strict=True))
        if j not in pos.values()
    )
    return pos


def fixtures():
    tk, fmt = resources()
    raw = list(
        map(json.loads, probe_path("mi", SOURCE, "cuda").read_text().splitlines())
    )
    _, observed = responses("mi", SOURCE, "cuda")
    before = {
        c.uid: (c, r, x)
        for c, r, x in zip(confirmation(SOURCE), raw, observed, strict=True)
    }
    pair = [tk.encode(d, add_special_tokens=False)[0] for d in TOKEN_PAIR]
    assert all(tk.decode([x]) == t for x, t in zip(pair, TOKEN_PAIR, strict=True))
    data = []
    for j in range(N):
        t = setup(j)
        c, r, x = before[f"hold_{j:02}_control_success"]
        assert len(c.messages) == 3 and c.messages[1]["tool_calls"] == [t.mark()]
        old = t.codes[0]
        other = old[:-3] + "6" + old[-2:]
        assert old[-3] == "1" and other not in t.codes
        body = "<tool_call>\n" + json.dumps(t.mark()) + "\n</tool_call>"
        serialized = tk.encode(body, add_special_tokens=False)
        prefix, _ = body.split(old)
        prompt = prefix + old[:-3]
        stem = tk.encode(prompt, add_special_tokens=False)
        assert (
            serialized[: len(stem) + 1] == stem + [pair[0]]
            and tk.decode(stem) == prompt
        )
        seqs = []
        for who in range(4):
            q = deepcopy(c)
            if who & 2:
                msg = q.messages[0]["content"]
                assert msg.count(old) == 1
                q.messages[0]["content"] = msg.replace(old, other)
            if who & 1:
                q.messages[1]["tool_calls"][0]["arguments"][t.idkey] = other
            s = q.prompt(fmt)
            ids = tk.encode(s + prompt, add_special_tokens=False)
            assert ids == tk.encode(s, add_special_tokens=False) + stem
            seqs.append(ids)
        reached = x[: len(stem)] == stem
        assert reached == (r["response"].startswith(prompt))
        repeated = r["response"] == body
        if repeated:
            assert reached and x[len(stem)] == pair[0]
        data.append(
            dict(
                uid=c.uid,
                family=t.service,
                positions=align(seqs, pair),
                tokens=pair,
                seqs=seqs,
                natural_prefix=reached,
                repeated=repeated,
                natural_digit=(
                    x[len(stem)] if reached and len(x) > len(stem) else None
                ),
            )
        )
    assert set(SEED).isdisjoint(CHECK) and SEED + CHECK == list(range(N))
    return data


def readings(z, pair):
    q = z.float()
    a, b = pair
    return torch.stack(
        (
            q[:, b] - q[:, a],
            q.argmax(1).float(),
            q[:, [a, b]].max(1).values - q.max(1).values,
        ),
        1,
    )


def headmask(ids):
    if ids is None:
        return list(range(HEADS))
    assert ids and len(set(ids)) == len(ids) and all(0 <= k < HEADS for k in ids)
    return list(ids)


class Paths:
    """At one decision, keep all earlier head outputs and all peer heads fixed."""

    def __init__(self, m, shape):
        self.m = m
        self.shape = shape
        self.ids = tensors(shape["seqs"], m.device)
        assert self.ids["attention_mask"].all()
        self.layers = m.model.layers
        self.writes = {}
        self.qkv = {}
        self.norm = []
        with ExitStack() as stack:
            for i, layer in enumerate(self.layers):

                def capture(b, args, k=i):
                    self.writes[k] = args[0].clone()

                stack.enter_context(
                    layer.self_attn.o_proj.register_forward_pre_hook(capture)
                )
                for tag in "qkv":
                    unit = getattr(layer.self_attn, tag + "_proj")

                    def observe(b, args, t, k=i, key=tag):
                        self.qkv[k, key] = t.clone()

                    stack.enter_context(unit.register_forward_hook(observe))
            stack.enter_context(
                m.model.norm.register_forward_pre_hook(
                    lambda mod, args: self.norm.append(args[0][:, -1].float())
                )
            )
            self.z, self.cache = input_at(m, self.ids, list(self.layers))
        assert len(self.writes) == len(self.layers) == 28 and len(self.norm) == 1
        self.tok = shape["tokens"]
        self.observed = readings(self.z, self.tok)
        self.perms = {
            k: torch.arange(4, device=m.device) ^ mask for k, mask in SOURCES.items()
        }
        self.perms["self"] = torch.arange(4, device=m.device)

    def contributions(self):
        # Signed contribution to the logit of '6' minus '1' after the
        # final RMS rescaling, with the denominator fixed per recipient.
        a, b = self.tok
        u = self.m.lm_head.weight[b].float() - self.m.lm_head.weight[a].float()
        target = u * self.m.model.norm.weight.float()
        h = self.norm[0]
        scale = (h.pow(2).mean(1) + self.m.model.norm.variance_epsilon).sqrt()
        projected = []
        for i, layer in enumerate(self.layers):
            x = layer.self_attn.o_proj
            p = target @ x.weight.float()
            direct = (self.writes[i][:, -1].float() * p).view(4, HEADS, WIDTH).sum(2)
            projected.append(direct / scale[:, None])
        return torch.stack(projected, 1)

    def swap(self, k, indices, source, part="head", rescue=False):
        p = self.perms[source]
        layer = self.layers[k]
        sel = headmask(indices)
        top = layer.self_attn
        original = self.writes[k]

        def replace(layer, args):
            x = args[0]
            u = original.clone().view(4, -1, HEADS, WIDTH)
            if rescue:
                u[:, -1] = original[p, -1].reshape(4, HEADS, WIDTH)
            if part == "head":
                other = original if rescue else original[p]
            else:
                assert not rescue
                other = x
            u[:, -1, sel] = other.view(4, -1, HEADS, WIDTH)[:, -1, sel]
            return (u.view_as(x),)

        with ExitStack() as stack:
            if part != "head":
                tags, subset = part.split(".")
                assert subset in ["source", "all", "except"]
                assert all(c in "qkv" for c in tags)
                for t in tags:
                    unit = getattr(top, t + "_proj")
                    donor = self.qkv[k, t][p]

                    def edit(b, args, x, v=donor, t=t):
                        if t == "q" or subset == "all":
                            return v
                        # The clamp at the output of attention discards
                        # all side effects on other heads and other positions.
                        pos = self.shape["positions"][source]
                        y = x.clone() if subset == "source" else v.clone()
                        y[:, pos] = v[:, pos] if subset == "source" else x[:, pos]
                        return y

                    stack.enter_context(unit.register_forward_hook(edit))
            stack.enter_context(top.o_proj.register_forward_pre_hook(replace))
            z = suffix(self.m, k, self.cache)
            if source == "self" or (rescue and len(sel) == HEADS):
                assert torch.equal(z, self.z)
        return z

    def check(self, k):
        self.swap(k, None, "self")
        for source in SOURCES:
            z = self.swap(k, None, source)
            v = self.swap(k, None, source, "qkv.all")
            assert torch.equal(z, v)
            self.swap(k, None, source, rescue=True)


def store(data):
    return sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()


def avg_signed(y, step):
    # row in which sender saw a one, donor saw a six, minus its converse
    return (y[[(u ^ step) for u in range(4)]] - y)[
        [i for i in range(4) if not i & step]
    ].mean(0)


def top(v, n):
    return v.flatten().abs().argsort(descending=True, stable=True)[:n].tolist()


def screen(m, data):
    summaries = []
    for j in SEED:
        obj = data[j]
        bank = Paths(m, obj)
        rank = bank.contributions()
        direct = {}
        acts = {}
        for source, bit in SOURCES.items():
            direct[source] = avg_signed(rank, bit).tolist()
            per_layer = []
            for i in range(28):
                if j == 0 and source == "user":
                    bank.check(i)
                moved = bank.swap(i, None, source)
                per_layer.append(readings(moved, bank.tok))
            acts[source] = torch.stack(per_layer).tolist()
        summaries.append(
            dict(observed=bank.observed.tolist(), projected=direct, block=acts)
        )
        print("layers", j + 1, len(SEED), flush=True)
    return summaries


def toward(x, normal, bit):
    signs = torch.tensor(
        [1 if not i & bit else -1 for i in range(4)], dtype=x.dtype, device=x.device
    )
    return ((x - normal) * signs).mean(-1)


def nominate(summaries):
    cand = set()
    relevant = {}
    for source, bit in SOURCES.items():
        projected = torch.tensor([r["projected"][source] for r in summaries]).mean(0)
        effects = torch.stack(
            [
                toward(
                    torch.tensor(s["block"][source])[:, :, 0],
                    torch.tensor(s["observed"])[:, 0],
                    bit,
                )
                for s in summaries
            ]
        ).mean(0)
        candidates = top(effects, 3)
        cand.update(candidates)
        relevant[source] = dict(
            layers=candidates,
            direct=[list(divmod(i, HEADS)) for i in top(projected, 4)],
            score=effects.tolist(),
            projected=projected.tolist(),
        )
    sites = sorted(
        {(i, h) for i in cand for h in range(HEADS)}
        | {tuple(x) for v in relevant.values() for x in v["direct"]}
    )
    return relevant, sites


def heads(m, data, sites, summaries):
    shortlist = defaultdict(lambda: defaultdict(list))
    metrics = []
    for j in SEED:
        obj = data[j]
        bank = Paths(m, obj)
        assert summaries[j]["observed"] == bank.observed.tolist()
        bysource = {}
        for source, bit in SOURCES.items():
            axs = []
            for l, h in sites:
                r = readings(bank.swap(l, [h], source), bank.tok)
                axs.append(r)
            vals = torch.stack(axs)
            bysource[source] = vals.tolist()
            value = toward(vals[:, :, 0], bank.observed[:, 0], bit)
            for cell, t in zip(sites, value.tolist(), strict=True):
                shortlist[source][cell].append(t)
        metrics.append(bysource)
        print("heads", j + 1, len(SEED), len(sites), flush=True)
    return metrics, {
        s: [sum(v[k]) / len(v[k]) for k in sites] for s, v in shortlist.items()
    }


def finalists(score, rank, sites):
    result = {}
    for k in SOURCES:
        r = top(torch.tensor(score[k]), 3)
        y = rank[k]["direct"][0]
        result[k] = dict(nominated=[sites[t] for t in r], projection=y)
    return result


@torch.inference_mode()
def run(data):
    verify()
    meta = get(RELEASE / "compiled.json")
    m = model_at(device="cuda")
    with choice(m, "mi"):
        tag = fingerprint(m)
        assert tag == meta["variants"]["mi"]["sha256"]
        info = screen(m, data)
        ranks, sites = nominate(info)
        metrics, changes = heads(m, data, sites, info)
        names = finalists(changes, ranks, sites)
        print(names, flush=True)
        put(
            OUT / "repeat-nominate.json",
            dict(
                source=store(data),
                model=tag,
                indices=SEED,
                by_layer=info,
                nominations=ranks,
                sites=sites,
                individual=metrics,
                changes=changes,
                winners=names,
            ),
        )
    assert fingerprint(m) == meta["original"]
    verify()


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    assert __debug__
    data = fixtures()
    print(
        "Aligned",
        len(data),
        sum(d["repeated"] for d in data),
        sum(d["natural_prefix"] for d in data),
        store(data),
    )
    if not a.check:
        run(data)
