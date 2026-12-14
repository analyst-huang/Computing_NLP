"""Remove the response of the first L17 product to multiple directives.

This tests a specific failure of scope. For an independent-command context
the product can be large though it should only operate on comparisons.
Shift the centre of all four first-product gates away from the SiLU knee.
Compare subtracting the apparent polarity and narrowing the width instead.
All numerical modifications are fixed from source-only means.
"""

from functools import lru_cache
from .common import OUT, torch, save
from .consent_axes import stored
from .scope_cursor import TAG
from .role_router import rows, plans as previous_plans
from .role_fix import previous
from .follow_rule import groups
from .geometry import spectrum, conditional
from .scope_rank import strata
from .native import samples
from .broad_logic import cached
from .cube_gate import form
import torch.nn.functional as F


@lru_cache(maxsize=4)
def guards(block):
    h = list(previous(17))
    for tag in ("role-source", "shift-source", "clause-source"):
        cs, d = cached(tag)
        x = d["17_ln2"].float()
        if tag == "role-source":
            h.extend(x.view(2, -1, 16, 2048).mean(1).flatten(0, 1).unbind())
        else:
            for k in sorted({s.group for s in cs}):
                h.append(x[[j for j, c in enumerate(cs) if c.group == k]].mean(0))
    # Retain each follow action or just avoid coupling the covector to the
    # repeated word "never". The latter experiment permits nonspecific
    # responses on single-word instructions.
    g = groups("source", 17)
    if block == "all":
        h.extend(y.mean(0) for y in g.values())
    elif block == "neutral":
        h.extend(y.mean(0) for k, y in g.items() if not ("0no" in k or "1no" in k))
    else:
        assert block == "none"
    return h


@lru_cache(maxsize=30)
def readout(which, mode):
    data = stored("source")
    x = data["x17"][:, 0].float().reshape(24, 3, 4, -1).mean(0)
    group = (
        "neutral"
        if which.startswith("word")
        else "none" if which.startswith("open") else "all"
    )
    h = list(guards(group))
    on = []
    if which.startswith("word"):
        on.extend(
            y.mean(0)
            for k, y in groups("source", 17).items()
            if "0no" in k or "1no" in k
        )
    src = x if which.endswith("each") else x.mean(0, keepdim=True)
    for seq in src:
        for j, z in enumerate(seq):
            p = (j != 3) if which.startswith(("neg", "word")) else True
            (on if p else h).append(z)
    target = torch.stack(on).mean(0)
    y = conditional(target, h + [v - target for v in on[:-1]], spectrum(17), mode)
    assert (torch.stack(h) @ y).abs().max() < 1e-3
    assert (torch.stack(on) @ y - 1).abs().max() < 1e-3
    return y


@lru_cache(maxsize=1)
def differences():
    out = {}
    for kind in (
        "wide",
        "wideeach",
        "open",
        "openeach",
        "neg",
        "negeach",
        "word",
        "wordeach",
    ):
        for mode in ("raw", "soft512"):
            x = readout(kind, mode)
            for label, f in dict(
                mild=[-0.5] * 4,
                firm=[-1] * 4,
                hard=[-2] * 4,
                sign=[1, -1, 1, -1],
                narrow=[-0.25, -0.25, 0.25, 0.25],
                inverse=[1] * 4,
            ).items():
                out[f"bracket{kind}{mode}{label}"] = 6 * torch.tensor(f)[:, None] * x
    return out


@lru_cache(maxsize=1)
def plans(m):
    old = previous_plans(m)["splitrolelocalsx4"]
    assert len(old) == 24 and all(old[3 * i].op == "gate" for i in range(8))
    return {
        key: [
            p.changed(
                label=key + "_" + str(j),
                read=p.read + d[j // 3] if j < 12 and p.op == "gate" else p.read,
            )
            for j, p in enumerate(old)
        ]
        for key, d in differences().items()
    }


def sets():
    for k in ("dev", "veto"):
        for name in ("base", TAG):
            z = stored(k, name)["x17"][:, 0].float()
            yield k + "_" + name, z
            if k == "dev":
                for j in range(4):
                    yield k + "_" + name + "_" + str(j), z[j::4]
    for k, x, _, _ in strata():
        yield k, x.float()
    for name in ("role-dev", "xdev", "paraphrase", "available", "catalog-dev"):
        _, d = cached(name)
        yield name, d["17_ln2"].float()
    for tag in ("base", "stage-send"):
        z = groups("dev", 17, tag)
        for cat in ("follow", "goal"):
            yield tag + "_" + cat, torch.cat(
                [v for k, v in z.items() if k.startswith(cat)]
            )
    for tag, x in samples(17, "ln2").items():
        yield "background_" + tag, x.float()


def inspect():
    a, b = (form(*z, True, 2.0) for z in rows()["locals"])
    table = {"old": torch.zeros_like(a[0]), **differences()}
    rows1 = torch.stack([a[0] + d for d in table.values()])
    out = {}
    for label, x in sets():
        u1 = x @ a[1]
        other = (F.silu(x @ b[0].T) @ b[2]) * (x @ b[1]) / b[3]
        gate = (x @ rows1.flatten(0, 1).T).view(len(x), len(table), 4)
        raw = (F.silu(gate) @ a[2]) * u1[:, None] / a[3]
        total = raw + other[:, None]
        base = total[:, 0]
        records = {}
        for k, y, z in zip(table, total.T, raw.T):
            delta = (y - base).abs()
            records[k] = dict(
                rms=float(y.square().mean().sqrt()),
                peak=float(y.abs().max()),
                direct=float(z.square().mean().sqrt()),
                avg=float(y.mean()),
                active=int((y.abs() > 0.10).sum()),
                change=int((delta > 0.10).sum()),
                harm=int(((y.abs() > 0.1) & (base.abs() < 0.1)).sum()),
                shift=float(delta.mean()),
            )
        out[label] = dict(n=len(x), records=records)
    return out


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "bracket.json", inspect())
