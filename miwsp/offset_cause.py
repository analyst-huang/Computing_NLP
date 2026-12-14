"""Does a change to the mean of a particular wire control the result?

Compare two physical programs that differ only in four up rows.
Intervene on their output at the last token. Separate changing it at this
position from changing earlier positions. Resolve effects of the changed
signal into the unlabeled within-block offset, single factors, and rest.
Projections on development blocks here are diagnostics only. No such
projections or reference calls are available to the free-running model.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
from .common import OUT, save, torch, model_at, tensors
from .literal_modes import basis
from .role_trace import intervene, report
from .role import factors
from .physical import input_at
from .free import fingerprint
from .suffix_screen import Stored, requests, suffix
from .offtarget import measure

OLD = "stage-steady"
GROUPS = {
    "offset": ["mean"],
    "polarity": ["P"],
    "literal": ["L", "V", "F"],
    "main": ["mean", "P", "L", "V", "F"],
    "agreement": ["LV"],
    "irrelevant": ["VF", "LF"],
}


def project(x, cols):
    b = torch.stack([basis()[s] for s in cols]).to(x)
    return b.T @ (b @ x) / 16


def factors_at(current, other):
    assert current.size(0) == 16 and current.size(1) == 4
    # Direct copies for both identity and full transfer, cast only at the end.
    yield "self", current
    yield "swap", other
    x, y = current.float(), other.float()
    d = y - x
    for k, names in GROUPS.items():
        p = project(x, names)
        q = project(d, names)
        yield "remove_" + k, x - p
        yield "transmit_" + k, x + q
        if k in ("offset", "main", "agreement"):
            yield "complement_" + k, x + d - q
        if k == "offset":
            yield "double_" + k, x + p
    yield "reverse_delta", x - d


def ensure_only_up(m, a, b):
    table = []
    for x, y in zip(a.entries, b.entries, strict=True):
        assert x[0].data_ptr() == y[0].data_ptr()
        assert torch.equal(x[1], y[1])
        if not torch.equal(x[-1], y[-1]):
            table.append(x[0].data_ptr())
    up = m.model.layers[17].mlp.up_proj.weight
    chosen = [i for i, r in enumerate(up.unbind()) if r.data_ptr() in table]
    assert chosen == sorted([411, 2033, 474, 774])
    return chosen


@torch.inference_mode()
def test(m, name):
    cases, ids, go, tgt = requests("role")
    assert len(cases) == 384
    a, b = Stored(m, OLD), Stored(m, name)
    cells = ensure_only_up(m, a, b)
    layer = m.model.layers[17]
    proj = layer.mlp.up_proj
    start = perf_counter()
    table = defaultdict(list)
    codes = defaultdict(list)
    for j in range(0, len(ids), 16):
        seq = tensors(ids[j : j + 16], m.device)
        assert seq["attention_mask"].all()
        first, ref = input_at(m, seq, [layer])
        assert torch.equal(first, suffix(m, 17, ref))
        table["original"].append(measure(first, tgt).cpu())
        old = {}
        raw = {}
        for p, arm in (("old", a), ("new", b)):

            def record(u, args, y):
                raw[p] = y[:, -1, cells].clone()

            with arm.active(), intervene([(proj, record)]):
                old[p] = suffix(m, 17, ref)
            if j == 0:
                with arm.active():
                    assert torch.equal(
                        old[p], m(**seq, use_cache=False, logits_to_keep=1).logits[:, 0]
                    )
            codes[p].append(raw[p].cpu().float())
            table[p].append(measure(old[p], tgt).cpu())
        for p, q, arm in (("old", "new", a), ("new", "old", b)):
            with arm.active():
                for key, u in factors_at(raw[p], raw[q]):

                    def replace(mod, args, y):
                        v = y.clone()
                        v[:, -1, cells] = u.to(y)
                        return v

                    with intervene([(proj, replace)]):
                        z = suffix(m, 17, ref)
                    if key == "self":
                        assert torch.equal(old[p], z)
                    table[p + "_" + key].append(measure(z, tgt).cpu())
        if j % 64 == 0:
            print(j, round(perf_counter() - start, 1), flush=True)
    series = {k: torch.cat(v) for k, v in table.items()}
    code = {k: torch.cat(v) for k, v in codes.items()}
    r = {}
    d = factors(len(cases))
    for p in ("old", "new"):
        vals = {
            k: v for k, v in series.items() if k == "original" or k.startswith(p + "_")
        }
        vals["edit"] = series[p]
        r[p] = report(vals, d)
        print(p, [(k, v["ok"], v["flips"]) for k, v in r[p].items()], flush=True)
    save(
        OUT / f"offset-{m.device.type}-{name}.json",
        dict(
            first=OLD,
            last=name,
            cells=cells,
            batch=16,
            factor_groups=GROUPS,
            verified_only_up=True,
            full_self_replay=True,
            raw={k: v.tolist() for k, v in code.items()},
            actual={k: v.tolist() for k, v in series.items()},
            scores=r,
        ),
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("arm")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    m = model_at(device=a.device)
    f = fingerprint(m)
    test(m, a.arm)
    assert f == fingerprint(m)
