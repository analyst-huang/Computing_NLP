"""Cross two subcircuits and two sentence types using physical weights.

In a single question swap one factor locally. Then transplant only the
width and common offset between contexts. The donor has the same service,
requested and observed literals, truth value and polarity. Test whether
the effects of perturbing each bank change places. No benchmark input.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from .common import OUT, WORK, save, model_at, torch, tensors
from .weights import read
from .physical import input_at
from .suffix_screen import requests, suffix, Stored
from .free import fingerprint
from .role_trace import intervene
from .role import MOVES, factors
from .four_path import decompose, H
from .offtarget import measure


def mapping():
    # two orders by two values of F, assigned to four different wordings
    j = torch.arange(384)
    order = j // 192
    service = (j // 16) % 12
    index = j % 8
    style = order * 2 + (j // 8) % 2
    q = style * 96 + service * 8 + index
    assert torch.equal(q.sort().values, j)
    assert torch.equal(j % 8, q % 8)
    return {"role": q, "cube": q.argsort()}


def split(g, u):
    return torch.stack(
        [
            torch.cat([decompose(v), w.float()], 1)
            for v, w in zip(g.chunk(2, 1), u.chunk(2, 1))
        ],
        1,
    )


def join(z):
    return torch.cat([t[:, :4] @ H for t in z.unbind(1)], 1), torch.cat(
        [t[:, 4:] for t in z.unbind(1)], 1
    )


def variants(z, other, control, panel):
    j = torch.arange(len(z))
    keys = ["tested", "observed", "cue"] + (["proposed"] if panel == "role" else [])
    for name, which in (
        ("own", z),
        ("across", other),
        ("service", control),
        ("switch", z.flip(1)),
    ):
        routed = z.clone()
        routed[:, :, 1:3] = which[:, :, 1:3]
        yield name, routed
        if name == "service":
            continue
        for k, bank in enumerate(("left", "right")):
            off = routed.clone()
            off[:, k, 4:] = 0
            yield name + "_" + bank + "_zero", off
            if name == "switch":
                continue
            for key in keys:
                moved = routed.clone()
                rows = j ^ MOVES[key]
                axes = slice(0, 1) if key == "cue" else slice(4, None)
                moved[:, k, axes] = z[rows, k, axes]
                yield name + "_" + bank + "_" + key, moved
        if name == "own":
            off = routed.clone()
            off[:, :, 4:] = 0
            yield "zeros", off


def summarize(scores, code):
    d = factors(len(code))
    out = {}
    for key, y in scores.items():
        r = key.split("_")[0]
        ref = scores[r]
        ok = y[:, 1].eq(151657) == (d["D"] > 0)
        out[key] = dict(
            n=len(y),
            ok=int(ok.sum()),
            flips=int((y[:, 1].eq(151657) != ref[:, 1].eq(151657)).sum()),
            mae=float((y[:, 0] - ref[:, 0]).abs().mean()),
            by_group=[int(g.sum()) for g in ok.chunk(4)],
        )
    moments = []
    for v in code.unbind(1):
        moments.append(
            dict(
                width=float(v[:, 1].mean()),
                common=float(v[:, 2].mean()),
                e=float((v[:, 4:].mean(1) * d["E"]).mean()),
                p=float((v[:, 0] * d["P"]).mean()),
            )
        )
    return dict(
        scores=out,
        moments=moments,
        actual={k: v.tolist() for k, v in scores.items()},
        readings=code.tolist(),
    )


@torch.inference_mode()
def trial(m, tag):
    timer = perf_counter()
    table = {}
    codes = {}
    arms = Stored(m, tag)
    assert arms.start == 17
    rows = read(WORK / "plans" / tag)
    cells = [op.row for op in rows if op.op == "gate"]
    assert len(set(cells)) == len(cells) == 8
    assert {op.layer for op in rows} == {17}
    layer = m.model.layers[17]
    b = layer.mlp
    maps = mapping()
    for panel in maps:
        data, ids, go, tgt = requests(panel)
        assert len(data) == 384 and torch.equal(factors(len(data))["D"] > 0, go)
        group = 16 if panel == "role" else 8
        values = []
        with arms.active():
            for i in range(0, len(data), group):
                x = tensors(ids[i : i + group], m.device)
                assert x["attention_mask"].all()
                seen = {}

                def collect(u, args, y):
                    seen[u] = y[:, -1, cells].cpu()

                with intervene([(u, collect) for u in (b.gate_proj, b.up_proj)]):
                    m(**x, use_cache=False, logits_to_keep=1)
                values.append(split(seen[b.gate_proj], seen[b.up_proj]))
        codes[panel] = torch.cat(values)
        table[panel] = (data, ids, group, tgt)
    for panel, x in maps.items():
        other = "cube" if panel == "role" else "role"
        data, ids, group, tgt = table[panel]
        for j, donor in enumerate(x.tolist()):
            a, c = data[j], table[other][0][donor]
            assert a.family == c.family and bool(a.calls) == bool(c.calls)
            assert a.messages[-1]["content"] == c.messages[-1]["content"]
        code = codes[panel]
        partner = codes[other][x]
        control = code.view(-1, 12, group, 2, 8).roll(1, 1).reshape_as(code)
        scores = defaultdict(list)
        for i in range(0, len(data), group):
            ix = slice(i, i + group)
            seq = tensors(ids[ix], m.device)
            base, ref = input_at(m, seq, [layer, b])
            assert torch.equal(suffix(m, 17, ref), base)
            scores["base"].append(measure(base, tgt).cpu())
            with arms.active():
                edit = suffix(m, 17, ref)
                if i == 0:
                    assert torch.equal(
                        m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0], edit
                    )
                for k, q in variants(code[ix], partner[ix], control[ix], panel):
                    gate, up = join(q)

                    def replace(u, args, y):
                        value = gate if u is b.gate_proj else up
                        z = y.clone()
                        z[:, -1, cells] = value.to(y)
                        if k == "own":
                            assert torch.equal(z, y)
                        return z

                    with intervene([(u, replace) for u in (b.gate_proj, b.up_proj)]):
                        changed = suffix(m, 17, ref)
                    if k == "own":
                        assert torch.equal(changed, edit)
                    scores[k].append(measure(changed, tgt).cpu())
            if i % 64 == 0:
                print(panel, i, round(perf_counter() - timer, 1), flush=True)
        z = summarize({k: torch.cat(v) for k, v in scores.items()}, code)
        z.update(
            tag=tag,
            cells=cells,
            batch=group,
            target=tgt,
            identical_self=True,
            cross=x.tolist(),
            service_shift=1,
            meta=arms.meta,
        )
        save(OUT / f"double-{m.device.type}-{tag}-{panel}.json", z)
        print(
            panel,
            [(k, v["ok"], v["flips"]) for k, v in z["scores"].items()],
            flush=True,
        )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("tag")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = model_at(device=a.device)
    f = fingerprint(m)
    trial(m, a.tag)
    assert f == fingerprint(m)
