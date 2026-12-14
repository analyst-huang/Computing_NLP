"""Where does a two-cell edit actually get the decision to leave arguments empty?

Measure the installed gates. Cross them by word and by mandatory scope.
Test a one-sided necessity/sufficiency statement for the newly installed
path. Compare the actual gates and the contributions predicted by direct
row algebra on the same recipient, not by fitting a probe.
"""

from argparse import ArgumentParser
from .blank_gate import EMPTY, CELLS, reads, plans, observed, compare
from .common import OUT, torch, save, model_at
from .offtarget import measure
from .weights import variant
from .free import fingerprint
import torch.nn.functional as F


def exchanged():
    t = torch.arange(240)
    for key, edits in [
        ("word", [(0, 1), (2, 3), (8, 9)]),
        ("required", [(0, 8), (1, 9)]),
        ("style", [(0, 2), (1, 3)]),
    ]:
        x = t.clone()
        for a, b in edits:
            x[a::10] = t[b::10]
            x[b::10] = t[a::10]
        assert torch.equal(x[x], t)
        yield key, x


def ranges():
    q = torch.arange(240)
    yield "all", q
    for i, key in enumerate(
        [
            "no",
            "yes",
            "skip",
            "include",
            "implicit",
            "requested",
            "none",
            "default",
            "id_no",
            "id_yes",
        ]
    ):
        yield key, q[i::10]


@torch.inference_mode()
def test(m, k):
    assert k.startswith("blankallsoft512") and k[-1] in "jpqst"
    d = observed("dev")
    b = m.model.layers[27]
    h = b.mlp
    idx = CELLS
    x = d["x27"]
    old = h(x)
    assert torch.equal(old, d["out"])
    mid = d["mid27"]
    r, t, bias, opt = reads(27, "all", "soft512")
    # All allowed programs have center 36 (r + .5 opt - bias).
    parts = dict(
        signal=36 * (x.float() @ r),
        optional=18 * (x.float() @ opt),
        offset=-36 * (x.float() @ bias),
    )
    contrasts = torch.stack([v for v in parts.values()]).sum(0)

    def eval_(z):
        return measure(m.lm_head(m.model.norm(mid + z)), EMPTY)

    actual = {"base": eval_(old)}
    assert torch.equal(actual["base"], d["decision"])
    ops = plans(m)[k]
    with variant(m, ops):
        g = h.gate_proj(x)
        u = h.up_proj(x)
        a = g[:, idx]
        y = u[:, idx]
        assert torch.equal(y[:, 0], y[:, 1])
        center = a.float().mean(-1)
        width = (a[:, 0] - a[:, 1]).float() / 2
        z = h(x)
        actual["edit"] = eval_(z)

        def route(key, gate=a, up=y):
            tg = g.clone()
            tu = u.clone()
            tg[:, idx] = gate
            tu[:, idx] = up
            actual[key] = eval_(h.down_proj(F.silu(tg) * tu))

        route("self")
        assert torch.equal(actual["edit"], actual["self"])
        route("mute", up=y * 0)
        # Shuffle paired gate inputs but leave every other residual contribution
        # on the recipient. A 'required' donor also has a different schema.
        for key, ix in exchanged():
            route(key + "_g", a[ix])
            route(key + "_u", a, y[ix])
            route(key + "_both", a[ix], y[ix])
            for part, val in parts.items():
                delta = (val[ix] - val)[:, None]
                route(key + "_" + part, (a.float() + delta).to(a))
            averaged = (a.float() + a[ix].float()) * 0.5
            route(key + "_average", averaged.to(a))
        # Zero this one direct term vs replacing the full factor.
        for part, val in parts.items():
            route("remove_" + part, (a.float() - val[:, None]).to(a))
    all_scores = {}
    for label, ix in ranges():
        rows = {}
        for name, v in actual.items():
            s = compare(d["empty"][ix], actual["base"][ix], v[ix])
            difference = actual["edit"][ix, 1] != v[ix, 1]
            s.update(
                switch=int(difference.sum()),
                undo=int((difference & (v[ix, 1] == actual["base"][ix, 1])).sum()),
            )
            rows[name] = s
        all_scores[label] = rows
    f = lambda v: dict(mae=float(v.abs().mean()), peak=float(v.abs().max()))
    report = dict(
        cells=CELLS,
        scope="dev",
        name=k,
        decomposition=dict(
            center=f(center - contrasts), width=f(width - 4 * x.float() @ t)
        ),
        scores=all_scores,
        terms={key: v.tolist() for key, v in parts.items()},
        gates=a.float().tolist(),
        up=y.float().tolist(),
        actual={key: v.tolist() for key, v in actual.items()},
    )
    save(OUT / f"blank-reverse-{k}.json", report)
    print(
        k,
        report["decomposition"],
        [(n, v["empty"], v["ok"]) for n, v in all_scores["all"].items()],
    )


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    ap = ArgumentParser()
    ap.add_argument("--name", default="blankallsoft512q")
    a = ap.parse_args()
    m = model_at()
    f = fingerprint(m)
    test(m, a.name)
    assert fingerprint(m) == f
