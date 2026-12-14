"""Inspect why the added late veto can interfere with a second action.

On every crossed-permission case with an observed sentence, repeat the
same sentence across all four instructions, changing only one word at
a time. Compare an actual weight swap with changing the new positive
authorization term inside the two additional gate preactivations.
"""

from argparse import ArgumentParser
from collections import defaultdict
import hashlib, json
import torch.nn.functional as F
from .common import OUT, WORK, torch, model_at, save, digest
from .late_permit import path
from .late_read import source, classes
from .current_scope import LABEL, TAG, histories
from .offtarget import measure
from .echo_turn import END
from .weights import read, variant
from .free import fingerprint
from .suffix_screen import Stored
from .scope_block import allow
from .veto_pair import CELLS


def groups(data, code):
    if code == "single":
        return classes(data)
    entries = data["records"]
    out = defaultdict(list)
    for index, r in enumerate(entries):
        if r["kind"] == "two":
            k = r["status_code"]
            assert k == index % 4
            out[f"cross_{k}"].append(index)
            if not r["donor"]:
                out[f"observed_{k}"].append(index)
        if not r["donor"]:
            s = r["kind"]
            out[s].append(index)
            if r["call"]:
                out[s + ("_wanted" if r["status"] == "ok" else "_wrong")].append(index)
            if r["allow"]:
                out[s + "_allowed"].append(index)
            else:
                out[s + "_denied"].append(index)
            if s == "veto":
                out[r["group"]].append(index)
    return dict(out)


def load(code):
    if code == "single":
        return source("free-" + TAG)
    assert code == "multiple"
    label = LABEL
    src = path(label, "cpu")
    info = json.loads((OUT / f"late-permit-{label}-cpu.json").read_text())
    assert digest(src) == info["sha256"]
    x = torch.load(src, weights_only=True)
    assert (
        x["stimuli"]
        == info["stimuli"]
        == hashlib.sha256(json.dumps(histories()).encode()).hexdigest()
    )
    assert x["model"] == info["model"]
    return x


def physical(stage):
    def read_tag(n):
        return read(WORK / "plans" / ("stage-" + n))

    initial = read_tag("both36")
    pgm = read_tag(stage)
    assert len(pgm) == len(initial) + 6
    for x, y in zip(pgm, initial):
        assert (
            x.meta() == y.meta()
            and torch.equal(x.read, y.read)
            and torch.equal(x.write, y.write)
        )
    tail = pgm[len(initial) :]
    assert all(p.layer == 27 for p in tail)
    assert tuple(p.row for p in tail if p.op == "gate") == CELLS
    return tail


def audit(scores, d, code):
    a = scores["original"]
    was = a[:, 1] == END
    match = (a[:, 1] == d["end"][:, 1]) & (
        a[:, 1] == torch.tensor([r["nxt"] for r in d["records"]])
    )
    own = torch.tensor([not r["donor"] for r in d["records"]])
    summary = {}
    for label, idx in groups(d, code).items():
        if label.endswith("replayed"):
            continue
        for suffix, ix in [
            ("", idx),
            ("_true", [j for j in idx if match[j] and own[j]]),
        ]:
            if not ix:
                continue
            current = {"n": len(ix)}
            for k, v in scores.items():
                stop = v[:, 1] == END
                current[k] = dict(
                    stop=int(stop[ix].sum()),
                    new=int((stop & ~was)[ix].sum()),
                    gone=int((~stop & was)[ix].sum()),
                    other=int((~stop & ~was & (a[:, 1] != v[:, 1]))[ix].sum()),
                    gap=float(v[ix, 0].mean()),
                )
            summary[label + suffix] = current
    return dict(n=int(own.sum()), match=int((match & own).sum()), by=summary)


@torch.inference_mode()
def run(m, code):
    d = load(code)
    x = d["x27"]
    mid = d["mid"]
    states = d["records"]
    selection = torch.arange(len(states))

    def evaluate(key, output):
        h = m.model.norm(mid + output)
        scores[key] = torch.cat([measure(m.lm_head(a), END) for a in h.split(64)])

    scores = {}
    net = m.model.layers[-1].mlp
    q = allow("multiall", "soft512")
    with Stored(m, TAG).active():
        assert fingerprint(m) == d["model"]
        evaluate("original", net(x))
        for stage in ("denysafe", "doubleend", "scopeend", "clearend", "secondend"):
            with variant(m, physical(stage)):
                evaluate(stage, net(x))
        with variant(m, physical("secondend")):
            gate = net.gate_proj(x)
            up = net.up_proj(x)
            term = -30 * (x.float() @ q)
            chosen = gate[:, CELLS]

            def modify(key, addition):
                g = gate.clone()
                g[:, CELLS] = (chosen.float() + addition[:, None]).to(gate)
                evaluate(key, net.down_proj(F.silu(g) * up))

            modify("same", term * 0)
            assert torch.equal(scores["same"], scores["secondend"])
            modify("subtract_protection", -term)
            modify("double_protection", term)
            if code == "multiple":
                both = torch.tensor([r["kind"] == "two" for r in states])
                for mask in (1, 2, 3):
                    peer = torch.where(both, selection ^ mask, selection)
                    assert torch.equal(peer[peer], selection)
                    modify("exchange" + str(mask), term[peer] - term)
    evidence = audit(scores, d, code)
    evidence.update(
        input=d["stimuli"],
        src_model=d["model"],
        term=term.tolist(),
        values={k: z.tolist() for k, z in scores.items()},
    )
    save(OUT / f"scope-handoff-{code}.json", evidence)
    print(code, evidence["n"], evidence["match"], flush=True)


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    a = ArgumentParser()
    a.add_argument("datasets", nargs="+", choices=["single", "multiple"])
    args = a.parse_args()
    m = model_at()
    for code in args.datasets:
        run(m, code)
