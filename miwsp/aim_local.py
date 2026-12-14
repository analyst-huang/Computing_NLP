"""Compare new W_Q slices at the last position alone on unedited histories."""

from argparse import ArgumentParser
from time import perf_counter
from .common import model_at, WORK, OUT, save, torch
from .weights import variant, read
from .replay import Replay
from .naming import extend
from .name_transfer import rotated, score, brief
from .aim_edit import L, writes, read as axes, cubes, MASKS, regions
from .aim_bundle import plans as supplied
from .weights import Piece


def pilot(m):
    c = cubes(m, "source")
    specs = supplied(m)
    for mode in ("soft512", "soft128", "raw", "cut512"):
        rs = axes(m, c, "pure", mode)
        for cue in ("opposite", "empty", "verb"):
            ws = writes(m, c, cue)
            for name, v in (
                ("both", (1.0, 1.0)),
                ("half", (0.5, 0.5)),
                ("onlyt", (1.0, 0.0)),
                ("onlys", (0.0, 1.0)),
                ("boost", (1.5, 1.5)),
                ("neg", (-0.5, -0.5)),
            ):
                if mode != "soft512" and name != "both":
                    continue
                key = mode + cue + name
                ops = []
                for j, (a, b, f) in enumerate(zip(rs, ws, v)):
                    if not f:
                        continue
                    for box in regions(MASKS["four"]):
                        ops.append(
                            Piece(
                                "pilot" + str(j) + "_" + str(box.start),
                                L,
                                "q",
                                b[box].clone(),
                                a.clone(),
                                f,
                                row=box.start,
                            )
                        )
                specs[key] = ops
    return specs


def screen(m, p, s, candidates):
    q0 = s[L]["q"]
    x = s[L]["pre"]
    p.actual = score(p, p.reference[None])[0]
    r = {}
    for name, ops in candidates.items():
        assert {(o.layer, o.op) for o in ops} == {(L, "q")}
        with variant(m, ops):
            r[name] = rotated(p, x, L)
    assert torch.equal(q0, rotated(p, x, L))
    values = {"base": q0, **r}
    out = {}
    keys = list(values)
    for k in range(0, len(keys), 6):
        group = keys[k : k + 6]

        def intervene(i, site, w):
            if i == L and site == "q":
                return torch.stack([values[n] for n in group])
            return w

        y = p.run(fn=intervene, start=L, x=x[None].expand(len(group), -1, -1))
        if not k:
            assert torch.equal(y[0], p.reference)
            with variant(m, candidates[group[1]]):
                assert torch.equal(p.run(start=L, x=x[None])[0], y[1])
        obs = score(p, y)
        for tag, o in zip(group, obs):
            out[tag] = dict(
                summary=brief(p, o),
                raw=o.tolist(),
                shift=(values[tag].float() - q0.float()).norm(dim=-1).mean(0).tolist(),
            )
        del y
    return out


@torch.inference_mode()
def main():
    ap = ArgumentParser()
    ap.add_argument("--names", nargs="+")
    ap.add_argument("--scope", default="pilot")
    a = ap.parse_args()
    m = model_at()
    start = perf_counter()
    specs = {k: read(WORK / "plans" / k) for k in a.names} if a.names else pilot(m)
    print("programs", len(specs), round(perf_counter() - start, 1), flush=True)
    table = {}
    for j in (2, 3, 1, 0):
        tag = f"cube-dev-{j}"
        p, s = extend(m, Replay(m, tag))
        table[tag] = screen(m, p, s, specs)
        save(OUT / f"aim-local-{a.scope}.json", table)
        print(
            tag,
            [v["summary"]["correct"] for v in table[tag].values()],
            round(perf_counter() - start, 1),
            flush=True,
        )
        del p, s


if __name__ == "__main__":
    main()
