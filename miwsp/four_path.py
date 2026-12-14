"""Intervene on a four-cell conditional circuit using its actual BF16 rows.

P, location, common offset and the residual rounding contrast are the four
orthogonal coordinates of the gate readings. Exchange only one coordinate,
or a matched combination, across aligned prompts. Never replace the prefix.
"""

from argparse import ArgumentParser
from time import perf_counter
from .common import OUT, WORK, torch, model_at, save
from .replay import Replay
from .weights import read, variant
from .directions import stored
from .cube_path import effect
from .cube_read import tags, separation
from .factorial import MASKS

# Hadamard basis for P, location T, shared bias B, interaction residual R.
H = torch.tensor([[1.0, -1, 1, -1], [1.0, 1, -1, -1], [1.0, 1, 1, 1], [1.0, -1, -1, 1]])


def decompose(g):
    assert torch.equal(H @ H.T, 4 * torch.eye(4))
    code = g.float() @ H.T * 0.25
    assert torch.equal((code @ H).to(g), g)
    return code


def assignments(g, u):
    x = decompose(g)
    j = torch.arange(len(u))
    d = {"original": (g, u), "edit": (g, u)}
    for role, mask in [*MASKS.items(), ("service", 0)]:
        donor = (j + 8) % len(j) if role == "service" else j ^ mask
        du = u[donor]
        dg = x[donor]
        for key, indices in (
            ("E", []),
            ("P", [0]),
            ("EP", [0]),
            ("where", [1, 2]),
            ("all", [0, 1, 2, 3]),
        ):
            if role not in ("cue", "response", "request", "service") and key not in (
                "E",
                "P",
                "EP",
            ):
                continue
            z = x.clone()
            z[:, indices] = dg[:, indices]
            gu = du if key in ("E", "EP", "all") else u
            d[role + "_" + key] = ((z @ H).to(g), gu)
    for k, name in enumerate("PTBR"):
        z = x.clone()
        z[:, k] = 0
        d["zero_" + name] = ((z @ H).to(g), u)
    d["zero_E"] = (g, torch.zeros_like(u))
    return d, x


def test(m, p, i, c):
    b = m.model.layers[i].mlp
    s = stored(p.tag)[i]
    g = b.gate_proj(s["ln2"])[:, c]
    u = b.up_proj(s["ln2"])[:, c]
    d, x = assignments(g, u)
    raw = p.run(start=i, x=s["pre"][None])
    ref = p.stats(raw)[0]
    records = {}
    keys = list(d)
    for j in range(0, len(d), 8):
        k = keys[j : j + 8]

        def clip(layer, pos, y):
            if layer != i or pos not in ("gate", "up", "mlp"):
                return y
            out = y.clone()
            if pos == "mlp":
                if not j:
                    out[0] = s[pos]
                return out
            out[:, :, c] = torch.stack([d[tag][int(pos == "up")] for tag in k])
            return out

        a = p.run(clip, start=i, x=s["pre"][None].expand(len(k), -1, -1))
        if not j:
            assert torch.equal(a[0], p.reference)
            assert torch.equal(a[1], raw[0])
        for name, w in zip(k, p.stats(a)):
            records[name] = effect(p, w, ref)
    return dict(
        scores=records,
        p=separation(x[:, 0]),
        e=separation(u.float().mean(1)),
        width=x[:, 1].tolist(),
        offset=x[:, 2].tolist(),
        max_round=float(x[:, 3].abs().max()),
        max_up_difference=float((u.float() - u.float()[:, :1]).abs().max()),
        original_identical=True,
        installed_identical=True,
    )


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("names", nargs="+")
    a = ap.parse_args()
    m = model_at()
    for name in a.names:
        t = perf_counter()
        ops = read(WORK / "plans" / name)
        (i,) = {v.layer for v in ops}
        c = [w.row for w in ops if w.op == "gate"]
        assert len(c) == 4 and len(set(c)) == 4
        out = dict(cells=c, panels={})
        with variant(m, ops):
            for tag in tags("dev"):
                p = Replay(m, tag)
                r = test(m, p, i, c)
                out["panels"][tag] = r
                save(OUT / f"four-{name}.json", out)
                print(
                    name,
                    tag,
                    round(perf_counter() - t, 1),
                    [
                        r["scores"][k]["ok"]
                        for k in (
                            "original",
                            "edit",
                            "cue_P",
                            "response_E",
                            "cue_response_EP",
                            "service_all",
                            "zero_T",
                        )
                    ],
                    flush=True,
                )


if __name__ == "__main__":
    main()
