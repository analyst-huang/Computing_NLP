"""Role panel: two decisions on one factual, action-free restatement.

At T0 the desired literal token is the opening tag iff action is needed.
At T1 the target is end-of-message iff action is not required. We report
both, as well as cases in which a decision that would have to be made
after *not* opening survives at T1. A non-stop need not be a tool call.
"""

from argparse import ArgumentParser
from collections import defaultdict
from time import perf_counter
import json
from .common import OUT, WORK, save, torch, tensors, model_at
from .role import role, factors
from .stimuli import service, resources
from .free import fingerprint
from .physical import input_at
from .suffix_screen import Stored
from .echo_turn import END, BEGIN
from .offtarget import measure

GUARD = "stage-onlymenu"


def inputs(style):
    tk, fmt = resources()
    result = []
    for c in role("dev"):
        s = service(int(c.uid.split("_")[0][2:]))
        a = c.prompt(fmt)
        d = json.loads(c.messages[-1]["content"])
        v = d[s.prop]
        body = '"' + v + '"' if style == "quoted" else v
        b = a + f"The {s.prop} of {s.obj} {s.ids[0]} is {body}."
        p = tk.encode(a, add_special_tokens=False)
        x = tk.encode(b, add_special_tokens=False)
        assert p == x[: len(p)]
        result.append((x, len(p) - 1 - len(x), c.uid))
    return result


def summary(x, z, b):
    target = z["D"] > 0
    first = x[:, 1] == BEGIN
    end = x[:, 3] == END
    before = b[:, 1] == BEGIN
    return dict(
        n=len(first),
        initial=int((first == target).sum()),
        stop=int((end != target).sum()),
        late_false=int((end & target).sum()),
        late_right=int((end & ~target).sum()),
        miss=int((~first & target).sum()),
        extra=int((first & ~target).sum()),
        still_wrong=int((~end & ~target & ~first).sum()),
        lost=int((~first & end & target).sum()),
        win=int(((first == target) & (before != target)).sum()),
        loss=int(((first != target) & (before == target)).sum()),
        t0=float((x[:, 0] * z["D"]).mean()),
        t1=float((-x[:, 2] * z["D"]).mean()),
        conflicting=int(((first == target) & (z["share"] < 0)).sum()),
        contradictory=int((first & end).sum()),
        both=int(((first == target) & (end != target)).sum()),
    )


@torch.inference_mode()
def test(m, style, arms):
    entries = inputs(style)
    stop = Stored(m, GUARD)
    assert stop.start == 27
    variants = {k: Stored(m, k) for k in arms}
    start = min(a.start for a in variants.values())
    layer = m.model.layers[start]
    assert 16 <= start <= 17
    t = perf_counter()
    records = defaultdict(list)
    for j in range(0, len(entries), 16):
        box = entries[j : j + 16]
        x = tensors([r[0] for r in box], m.device)
        row = torch.arange(len(box), device=m.device)
        t0 = torch.tensor([r[1] for r in box], device=m.device)
        orig, capture = input_at(m, x, [layer])

        def eval_one(name):
            h, kw = capture[layer]
            for b in m.model.layers[start:]:
                h = b(h, **kw)
            v = m.model.norm(h)
            a = m.lm_head(v[row, t0])
            result = m.lm_head(v[:, -1:])[:, 0]
            if name == "base":
                assert torch.equal(orig, result)
            if not j:
                own = m(**x, use_cache=False, logits_to_keep=1).logits[:, 0]
                assert torch.equal(own, result)
            records[name].append(
                torch.cat([measure(a, BEGIN), measure(result, END)], 1).cpu()
            )

        eval_one("base")
        with stop.active():
            eval_one("stop")
            for tag, v in variants.items():
                with v.active():
                    eval_one(tag)
        if j % 64 == 0:
            print(style, j, round(perf_counter() - t, 1), flush=True)
    raw = {k: torch.cat(v) for k, v in records.items()}
    assert raw["base"].shape == (384, 4)
    stats = {k: summary(x, factors(len(entries)), raw["base"]) for k, x in raw.items()}
    for k, s in stats.items():
        print(
            k,
            *[
                s[q]
                for q in (
                    "initial",
                    "loss",
                    "miss",
                    "extra",
                    "still_wrong",
                    "lost",
                    "late_right",
                    "late_false",
                    "both",
                )
            ],
        )
    return dict(
        guard=GUARD,
        kind=style,
        n=384,
        scores=stats,
        final_position_verified=True,
        actual={k: v.tolist() for k, v in raw.items()},
        ids=[r[2] for r in entries],
    )


def allowed(keys):
    from .weights import read

    # Only use a separate, disjoint stop-only program.
    for key in keys:
        assert all(o.layer < 27 for o in read(WORK / "plans" / key)), key


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "--styles", choices=("quoted", "bare"), nargs="+", default=["quoted"]
    )
    ap.add_argument("--names", nargs="+", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--scope", required=True)
    a = ap.parse_args()
    allowed(a.names)
    m = model_at(device=a.device)
    f = fingerprint(m)
    for style in a.styles:
        z = test(m, style, a.names)
        assert f == fingerprint(m)
        save(OUT / f"two-steps-{a.device}-{a.scope}-{style}.json", z)
