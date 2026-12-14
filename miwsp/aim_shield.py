"""Keep the query displacements fixed and vary their null spaces.

The old covectors leave mean responses on real updates unchanged, yet
lose some real updates. Compare protects on every update, on selected
strata, on individual nonces, and on nuisance differences. Use source
data only. Dense constraints do not exclude effects through other tokens.
"""

from functools import lru_cache
from .common import OUT, save, model_at, torch
from .aim_edit import L, guard_means, bank, powers, cubes, purpose, nonce, conditional
from .aim_bundle import plans as supplies


def bounds(m, c, scope, mode="soft512"):
    z = purpose("source", "role")
    g = purpose("source", "goal")
    a = nonce(m, "source")
    ordinary = list(guard_means(L, "ln1")) + [h.mean(0) for h in bank().values()]
    # The source cube has 2 matching styles per outcome. Keep the
    # read magnitude equal on those four means, regardless of frequency.
    pos = [[c[k]["empty"].mean(0) for k in (j, j + 2)] for j in (0, 1)]
    inactive = list(z)
    controls = list(a)
    means = []
    if scope == "order":
        # Reduce drift due to order of definitions and the choice of service.
        for j in range(4):
            x = c[j]["empty"].view(12, 4, 2048).mean(1)
            means.extend(x[:-1] - x.mean(0))
    if scope in ("nonce", "update", "match", "dense", "extra"):
        for h in a:
            ordinary.extend(list(h))
        controls = []
    if scope in ("active", "update", "target", "match", "dense", "extra", "syntactic"):
        inactive.extend(g[2::3])
    if scope in ("menu", "match", "dense", "extra", "syntactic"):
        inactive.extend(g[9:11])
    if scope == "dense":
        inactive.extend(g[j] for j in (0, 1, 3, 4, 6, 7))
    if scope in ("target", "match", "extra"):
        for j in (6, 7):
            pos[1 - j % 3].append(g[j].mean(0))
    if scope in ("extra", "syntactic"):
        # Protect the common modes of explicit verbal contexts.
        means.extend(u[n].mean(0) for u in c for n in ("opposite", "verb"))
    means.extend(u.mean(0) for u in controls)
    if scope in ("means", "syntactic", "soft"):
        means.extend(u.mean(0) for u in inactive)
    else:
        for u in inactive:
            ordinary.extend(u)
    if scope in ("means", "soft"):
        means.extend(u.mean(0) for u in g[2::3] + g[9:11])
    if scope == "soft":
        mode = "soft128"
    v, w = [torch.stack(x).mean(0) for x in pos]
    guards = ordinary + means + [h - k for z, k in zip(pos, [v, w]) for h in z[:-1]]
    t = (v + w) / 2
    d = (v - w) / 2
    out = (
        conditional(t, guards + [d], powers(), mode),
        conditional(d, guards + [t], powers(), mode),
    )
    assert (torch.stack(guards) @ torch.stack(out).T).abs().max() < 0.001
    assert torch.allclose(
        torch.stack([v, w]) @ torch.stack(out).T,
        torch.tensor([[1.0, 1.0], [1.0, -1.0]]),
        atol=0.001,
    )
    return out


NAMES = (
    "order",
    "nonce",
    "active",
    "menu",
    "update",
    "match",
    "dense",
    "target",
    "extra",
    "syntactic",
    "means",
    "soft",
    "roles",
)


@lru_cache(maxsize=1)
@torch.inference_mode()
def plans(m):
    c = cubes(m, "source")
    parent = supplies(m)
    table = {}
    for scope in NAMES:
        r, p = bounds(m, c, scope)
        for k in (16, 64):
            ref = parent["supplyopptop" + str(k)]
            key = "guardq" + str(k) + scope
            assert len(ref) == 4
            table[key] = [
                op.changed(read=r if j < 2 else p, label=f"aim{key}_{j//2}_{op.row}")
                for j, op in enumerate(ref)
            ]
    return table


@torch.inference_mode()
def diagnostic(m):
    u = cubes(m, "source")
    v = cubes(m, "dev")
    inputs = dict(bank())
    inputs.update({f"nonce{j}": t for j, t in enumerate(nonce(m, "dev"))})
    inputs.update({f"style{j}": t["empty"] for j, t in enumerate(v)})
    inputs["role"] = torch.cat(purpose("dev", "role"))
    from .common import WORK

    if (WORK / "purpose-goal-dev.pt").exists():
        goal = purpose("dev", "goal")
        inputs.update({f"goal{j}": x for j, x in enumerate(goal)})
        inputs["updates"] = torch.cat(goal[2::3])
    result = {}
    for scope in NAMES:
        s = torch.stack(bounds(m, u, scope))
        tag = {}
        for k, x in inputs.items():
            z = x @ s.T
            tag[k] = dict(
                n=len(x),
                mean=z.mean(0).tolist(),
                rms=z.square().mean(0).sqrt().tolist(),
                max=z.abs().max(0).values.tolist(),
            )
        result[scope] = dict(norm=s.norm(dim=-1).tolist(), data=tag)
        print(
            scope,
            [
                [round(v, 2) for v in tag[k]["rms"]]
                for k in ("style2", "role", "updates", "nonce0", "plain_reply")
                if k in tag
            ],
            flush=True,
        )
    return result


if __name__ == "__main__":
    save(OUT / "qshield-read.json", diagnostic(model_at()))
