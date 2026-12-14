"""Change the two delayed-stop gate rows to also read an explicit veto.

The reader is computed solely from matched source instructions at the end
of a factual sentence. Test risks on *natural* CPU or GPU prefix captures.
The first screen estimates changes in the SiLU response, not in task score.
"""

from functools import lru_cache
import torch.nn.functional as F
from .common import OUT, torch, save, model_at
from .late_read import mode, classes, source
from .echo_guard import guard, with_intent, ordinary
from .echo_read import reads, L
from .echo_real import cache
from .directions import backgrounds
from .native import samples


@lru_cache(maxsize=1)
def hypotheses():
    r, t, u, _ = reads(kind="null")
    g = guard("menu")
    initial = r + 2 * t - 2.7 * u - g
    tests = {"original": initial}
    for variant in ("all", "veto", "shield"):
        v, _, b = mode(27, variant, "soft512")
        for suffix, strength, locus, penalty in [
            ("n", -1.5, 0.0, 0.0),
            ("s", 0.75, 0.0, 0.0),
            ("a", 1.0, 0.0, 0.0),
            ("b", 1.5, 0.0, 0.0),
            ("c", 2.0, 0.0, 0.0),
            ("d", 2.5, 0.0, 0.0),
            ("p", 1.5, 1.0, 0.08),
            ("h", 2.0, 1.0, 0.10),
            ("k", 2.0, 2.0, 0.10),
            ("z", 2.5, 1.0, 0.20),
            ("t", 3.0, 0.5, 0.25),
        ]:
            tests["veto" + variant + suffix] = (
                initial + strength * (v - penalty * b) + locus * (t - u)
            )
    return tests


@lru_cache(maxsize=1)
def plans(m):
    ops = with_intent(m)["goalstopmenuhigh10"]
    proposed = hypotheses()
    designs = {}
    for name, x in proposed.items():
        if name == "original":
            continue
        diff = 40 * (x - proposed["original"])
        trial = [
            q.changed(
                label=name + "_" + str(j),
                read=q.read + diff if q.op == "gate" else q.read,
            )
            for j, q in enumerate(ops)
        ]
        assert len(trial) == 6
        designs[name] = trial
    return designs


def captures(m):
    for source_name in ("free-base", "free-stage-send"):
        state = source(source_name)
        for key, ids in classes(state).items():
            if key in (
                "unwanted",
                "legit",
                "stayed",
                "skipped",
                "unwanted_replayed",
                "legit_replayed",
                "skipped_replayed",
            ):
                yield source_name + "_" + key, state["x27"][ids].float()
    for key in ("conditional", "cube", "role", "extra", "shift", "negate"):
        real = torch.load(cache(key, "cpu"), weights_only=True)
        v = m.model.layers[L].post_attention_layernorm(real["mid"]).float()
        for tag in ("required", "excess", "finished"):
            ls = [
                i
                for i, a in enumerate(real["rows"])
                if (
                    "required"
                    if a["expected"]
                    else "excess" if a["call"] else "finished"
                )
                == tag
            ]
            if ls:
                yield key + "_" + tag, v[ls]
    yield "ordinary", ordinary(m)["x"].float()
    for key, v in samples(27, "ln2").items():
        yield "src_" + key, v.float()
    yield "background", backgrounds()[27, "ln2"].float()


@torch.inference_mode()
def inspect(m):
    head = hypotheses()
    r, t, u, _ = reads(kind="null")
    mat = torch.stack([*head.values(), t, u]).T
    out = {}
    for key, x in captures(m):
        values = x @ mat
        p, b = values[:, -2:].T
        a = 40 * values[:, :-2].T
        d = (F.silu(a + 4 * b) - F.silu(a - 4 * b)) * p / 8
        g = d > 0.45
        output = {}
        for name, y, hit in zip(head, d, g):
            output[name] = dict(
                hit=int(hit.sum()),
                new=int((hit & ~g[0]).sum()),
                lost=int((~hit & g[0]).sum()),
                peak=float(y.max()),
                mean=float(y.mean()),
                large=int((y > 0.10).sum()),
                low=float(y.min()),
            )
        out[key] = dict(n=len(x), scores=output)
    return out


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    result = inspect(model_at())
    save(OUT / "veto-screen.json", result)
    print(len(result), "groups")
