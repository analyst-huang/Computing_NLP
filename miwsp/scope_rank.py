"""Break down conditional transfer by the actual comparison, polarity and scope.

On the older single-condition panel P is positive for every prompt.
The opposite sign on a stop clause can be confounded with negative P.
"""

from collections import defaultdict
from .common import OUT, WORK, model_at, save, torch
from .broad_logic import cached
from .read_shift import INVERSE
from .weights import variant, read
from .four_path import decompose
from .cube_read import labels, tags
from .directions import inputs


def strata():
    for name in ("if_dev", "shift-dev", "extra"):
        cs, r = cached(name)
        x = r["17_ln2"]
        yield name, x, [c.group for c in cs], torch.tensor(
            [1.0 if c.calls else -1.0 for c in cs]
        )
    for t, z in zip(tags("dev"), inputs(17, "ln2", tags("dev"))):
        yield t, z, [t] * len(z), labels(len(z))["D"]


def inspect(m, name, groups=None):
    ops = read(WORK / "plans" / name)
    (i,) = {t.layer for t in ops}
    c = [t.row for t in ops if t.op == "gate"]
    assert len(c) == 4 and i == 17
    out = {}
    if groups is None:
        groups = strata()
    with variant(m, ops):
        b = m.model.layers[i].mlp
        for key, x, labels_list, asked in groups:
            ix = defaultdict(list)
            for j, label in enumerate(labels_list):
                ix[label].append(j)
            z = x.bfloat16()
            gu = b.gate_proj(z)[:, c]
            u = b.up_proj(z)[:, c].float()
            p, t, bias, rest = decompose(gu).T
            e = u.mean(1)
            action = (b.act_fn(gu).float() * u) @ torch.tensor([1.0, -1.0, -1.0, 1.0])
            groups_out = {}
            for name2, idx in ix.items():
                if key.startswith("cube-"):
                    P = labels(len(z))["P"][idx]
                elif key == "extra":
                    P = torch.zeros(len(idx))
                else:
                    inv = (
                        name2.removeprefix("shift_")
                        .removesuffix("_act")
                        .removesuffix("_skip")
                        in INVERSE
                    )
                    P = torch.full((len(idx),), -1.0 if inv else 1.0)
                E = P * asked[idx]
                groups_out[name2] = dict(
                    n=len(idx),
                    location=float(t[idx].mean() / 3),
                    common=float(-bias[idx].mean() / 12),
                    e_ok=int((e[idx] * E > 0).sum()),
                    p_ok=int((p[idx] * P > 0).sum()),
                    p=float((p[idx] * P).mean() / 6),
                    polarized=int((action[idx] * asked[idx] > 0).sum()),
                    reversed=int((action[idx] * asked[idx] < 0).sum()),
                    coefficient=float((action[idx] * asked[idx]).mean()),
                    amplitude=float(action[idx].abs().mean()),
                )
            out[key] = groups_out
    return out


if __name__ == "__main__":
    m = model_at()
    data = {}
    for name in ("stage-fence", "stage-fenceh", "stage-fences"):
        d = inspect(m, name)
        data[name] = d
        save(OUT / "scope-breakdown.json", data)
        print(name, flush=True)
        for key in ("if_dev", "shift-dev"):
            for group, r in d[key].items():
                if name == "stage-fence" or key == "if_dev":
                    print(
                        group,
                        r["e_ok"],
                        r["p_ok"],
                        r["polarized"],
                        round(r["location"], 2),
                        round(r["p"], 2),
                        round(r["common"], 2),
                        flush=True,
                    )
