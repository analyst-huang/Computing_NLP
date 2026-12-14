"""Late control: distinguish number of commands from which has permission.

Use only the same source states as scope_block. Compute separate input
contrasts with and without a constraint for each action. No learning,
scaling by outcomes, adaptation of weights, or test requests.
"""

from functools import lru_cache
import json
from .common import OUT, torch, save, model_at
from .scope_handoff import load, groups
from .consent_axes import stored
from .echo_read import reads
from .veto_pair import plans as prior, denial
from .veto import captures
from .scope_block import allow
from .late_read import groupings
from .echo_guard import keep, plain_groups, actions
from .geometry import conditional, spectrum
from .follow_rule import groups as initial, mean
import torch.nn.functional as F


@lru_cache(maxsize=24)
def number(by_action, metric, guard, reverse):
    d = stored("source")
    assert [x["calls"] for x in d["meta"]] == [0, 1, 1, 2] * 72
    singles = [z for v in groupings(27).values() for z in v]
    x = d["x27"][:, 1].float().reshape(24, 3, 4, -1).mean(0)
    multi = list((x if by_action else x.mean(0, keepdim=True)).flatten(0, 1).unbind())
    on, off = (singles, multi) if reverse else (multi, singles)
    if guard:
        off += list(keep())
        for pool in (initial("source", 27), plain_groups(), actions("source")):
            off.extend(y.mean(0) for y in pool.values())
    center = mean(on)
    r = conditional(center, off + [v - center for v in on[:-1]], spectrum(27), metric)
    assert (torch.stack(on) @ r - 1).abs().max() < 0.002
    assert (torch.stack(off) @ r).abs().max() < 0.002
    return r


def signs():
    _, p, b, _ = reads(kind="null")
    for metric in ("raw", "soft512"):
        for by_action in (False, True):
            for guard in (False, True):
                for reverse in (False, True):
                    code = (
                        ("one" if reverse else "two")
                        + ("set" if by_action else "all")
                        + metric
                        + ("protect" if guard else "loose")
                    )
                    n = number(by_action, metric, guard, reverse)
                    yield code, b - n if reverse else n
        for k in ("multiall", "bothall", "laterall"):
            yield k + metric, allow(k, metric)


@lru_cache(maxsize=1)
def designs():
    _, p, b, _ = reads(kind="null")
    base = denial("guarded") + p - 1.3 * b
    bank = {"old": base}
    for code, v in signs():
        for letter, gain in (("a", 0.25), ("b", 0.5), ("c", 1.0)):
            bank["number" + code + letter] = base - gain * v
    return bank


@lru_cache(maxsize=1)
def plans(m):
    ref = prior(m)["postdenyguardedc"]
    d = designs()
    return {
        key: [
            o.changed(
                label=key + "_" + str(i),
                read=o.read + 60 * (g - d["old"]) if o.op == "gate" else o.read,
            )
            for i, o in enumerate(ref)
        ]
        for key, g in d.items()
        if key != "old"
    }


def view(code):
    d = load(code)
    proof = json.loads((OUT / f"scope-handoff-{code}.json").read_text())
    assert d["stimuli"] == proof["input"] and d["model"] == proof["src_model"]
    pred = proof["values"]["original"]
    ok = {
        i
        for i, (a, b, t) in enumerate(zip(d["end"], pred, d["records"], strict=True))
        if not t["donor"] and a[1].item() == b[1] == t["nxt"]
    }
    assert len(ok) == proof["match"]
    for k, j in groups(d, code).items():
        if code == "single":
            if k not in ("legit", "unwanted", "other", "stayed", "skipped"):
                continue
        elif k not in (
            "two_wanted",
            "two_wrong",
            "veto_wanted",
            "veto_wrong",
            "veto_allowed",
            "veto_denied",
            "two_allowed",
            "two_denied",
            "observed_2",
            "veto_protect_pin",
            "veto_protect_read",
        ):
            continue
        yield k, d["x27"][[i for i in j if i in ok]].float()


@torch.inference_mode()
def inspect(m, bank=None):
    _, p, b, _ = reads(kind="null")
    d = designs() if bank is None else bank
    rows = torch.stack(list(d.values())).T
    out = {}
    for k, x in [*view("single"), *view("multiple"), *captures(m)]:
        if not len(x):
            continue
        assert k not in out
        z = x @ rows
        w = 4 * (x @ b)[:, None]
        a = (x @ p)[:, None]
        h = (F.silu(60 * z + w) - F.silu(60 * z - w)) * a / 8
        out[k] = dict(
            n=len(x),
            scores={
                key: dict(
                    hit=int((y > 0.5).sum()),
                    minor=int((y.abs() > 0.1).sum()),
                    lo=float(y.min()),
                    peak=float(y.max()),
                    mean=float(y.mean()),
                    average_gate=float(g.mean()),
                )
                for key, y, g in zip(d, h.T, z.T)
            },
        )
    return out


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    save(OUT / "number-screen.json", inspect(model_at()))
