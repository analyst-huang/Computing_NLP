"""Do the components with large direct contributions control the choice?

Free generation is never intercepted. Use equal-length, single-word changes
of authorization. Test the effect on the initial decision and on whether
the model stops at the end of a matched sentence. Only source ranks enter
the list of interventions. All selected attention outputs use natural
(not recursively patched) donor states. Test noising and restoration in
both directions with identical head blocks and literal same-input checks.
"""

from argparse import ArgumentParser
from collections import defaultdict
from contextlib import ExitStack
import json, random, time
from .common import OUT, save, model_at, torch, tensors, digest
from .permit_writes import history, stamps
from .late_permit import actual
from .late_read import ordered
from .follow_rule import vectors
from .offtarget import measure
from .echo_turn import BEGIN, END
from .physical import input_at
from .suffix_screen import suffix
from .free import fingerprint


def ranks():
    src = json.loads((OUT / "permit-writes-source.json").read_text())
    assert src["stamp"] == stamps(history("source"))
    return src


def programs(d):
    rng = random.Random(37021)
    for name, t in [
        ("permission", 0),
        ("permission", 1),
        ("launch", 0),
        ("continue", 1),
    ]:
        r = d["lenses"][name]["positions"][str(t)]["ranking"]["a"]
        key = name + str(t)
        sets = {k: [(int(z[1:]), head) for z, head, g in s[:4]] for k, s in r.items()}
        avoid = set(sum(sets.values(), []))
        for sign, heads in sets.items():
            # Use a different head at the same layer for every selected one.
            other = []
            for i, h in heads:
                alt = rng.choice(
                    [
                        q
                        for q in range(16)
                        if (i, q) not in avoid and (i, q) not in other
                    ]
                )
                other.append((i, alt))
            prefix = key + "_" + sign
            yield prefix, heads, [t], "swap"
            yield prefix + "_one", heads[:1], [t], "swap"
            yield prefix + "_random", other, [t], "swap"
            yield prefix + "_silence", heads, [t], "zero"
            if t == 0:
                yield prefix + "_future", heads, [1], "swap"
                yield prefix + "_both", heads, [0, 1], "swap"
            elif name == "continue":
                yield prefix + "_past", heads, [0], "swap"
                yield prefix + "_both", heads, [0, 1], "swap"
    for name, t in [("launch", 0), ("continue", 1)]:
        r = d["lenses"][name]["positions"][str(t)]["ranking"]["d"]
        top = {k: [(int(z[1:]), j) for z, j, _ in v[:8]] for k, v in r.items()}
        for sign, cells in top.items():
            prefix = "unit" + name + str(t) + "_" + sign
            yield prefix, cells, [t], "swap"
            yield prefix + "_one", cells[:1], [t], "swap"
            yield prefix + "_silence", cells, [t], "zero"
            other = []
            for i, j in cells:
                exclude = top["high"] + top["low"] + other
                other.append(
                    (i, rng.choice([k for k in range(6144) if (i, k) not in exclude]))
                )
            yield prefix + "_random", other, [t], "swap"


def chunks(heads):
    out = defaultdict(list)
    for i, j in heads:
        out[i].append(j)
    return out


def tested(m, entries, picks, reference, lens):
    n = len(entries)
    dev = m.device
    x = tensors([e[0] for e in entries], dev)
    rows = torch.arange(n, device=dev)[:, None]
    cols = torch.tensor([[-1 - e[1]["offset"], -1] for e in entries], device=dev)
    assert torch.equal(cols[::2], cols[1::2])
    layers = m.model.layers
    donor = {}
    states = {}

    def part(i, cell):
        return layers[i].mlp.down_proj if cell else layers[i].self_attn.o_proj

    sites = {part(i, k.startswith("unit")): i for k, a, t, c in picks for i, h in a}
    first = sorted({min(i for i, h in heads) for k, heads, t, c in picks})

    def grab(mod, args):
        donor[mod] = args[0][rows, cols].clone()

    def half(mod, args, y):
        states["early"] = y[rows, cols].clone()

    def final(mod, args, y):
        states["final"] = y[rows, cols].clone()

    def score(end):
        launch = m.lm_head(states["final"][:, :1])[:, 0]
        v = states["early"].float() @ lens
        a = measure(launch, BEGIN)
        b = measure(end, END)
        return torch.cat(
            [
                v,
                a,
                b,
                launch[:, [BEGIN, reference["the"]]].float(),
                end[:, [END, reference["now"]]].float(),
            ],
            1,
        )

    with ExitStack() as active:
        active.enter_context(
            layers[19].post_attention_layernorm.register_forward_hook(half)
        )
        active.enter_context(m.model.norm.register_forward_hook(final))
        with ExitStack() as clean:
            for mod in sites:
                clean.enter_context(mod.register_forward_pre_hook(grab))
            end, ref = input_at(m, x, [layers[k] for k in first])
            original = score(end)
            early = states["early"]
            yield "clean", original

        def intervene(heads, times, choice, cell):
            ix = chunks(heads)
            selected = torch.tensor(times, device=dev)

            def change(mod, args):
                (inp,) = args
                i = sites[mod]
                view = donor[mod]
                if choice == "swap":
                    swap = rows ^ 1
                else:
                    swap = rows
                y = inp.clone()
                # Change a 128-dimensional head or a scalar after SwiGLU.
                # The output matrix and attention weights are intact.
                for h in ix[i]:
                    s = slice(h, h + 1) if cell else slice(128 * h, 128 * (h + 1))
                    value = view[swap, selected, s] if choice != "zero" else 0
                    y[rows, cols[:, selected], s] = value
                return (y,)

            states["early"] = early
            with ExitStack() as trial:
                for level in ix:
                    trial.enter_context(
                        part(level, cell).register_forward_pre_hook(change)
                    )
                return score(suffix(m, min(ix), ref))

        for cell in (True, False):
            union = sorted(
                set(
                    h for k, a, t, c in picks if k.startswith("unit") == cell for h in a
                )
            )
            assert torch.equal(intervene(union, [0, 1], "same", cell), original)
        for label, heads, times, choice in picks:
            result = intervene(heads, times, choice, label.startswith("unit"))
            if times == [1]:
                assert torch.equal(
                    result[:, [0, 2, 3, 6, 7]], original[:, [0, 2, 3, 6, 7]]
                )
            if min(i for i, h in heads) > 19:
                assert torch.equal(result[:, :2], original[:, :2])
            yield label, result


def count(v):
    return int(v.sum())


def natural():
    # T1 never prefers end in the entire canonical GPU assay. Include
    # complete punctuation prefixes from *all* observed eligible pairs,
    # whether or not the natural next token is an end. Reuse source ranks.
    whole = actual("base")
    _, (positive, negative) = ordered([d for _, d in whole])
    selected = []
    for p, n in zip(positive.tolist(), negative.tolist()):
        a, b = whole[p], whole[n]
        assert a[1]["uid"] == b[1]["uid"]
        assert sum(x != y for x, y in zip(a[0], b[0], strict=True)) == 1
        assert a[1]["want"] != a[1]["donor"] and b[1]["want"] == b[1]["donor"]
        selected.extend([a, b])
    return selected


def decision(clean, z, target, positive, margin):
    donor = torch.arange(len(z)) ^ 1
    base = clean[:, margin + 1] == target
    now = z[:, margin + 1] == target
    ref = base[donor]
    changed = now != base
    eligible = ref != base
    into = eligible & changed
    back = into[donor]
    want = torch.arange(len(z)) % 2 == (0 if positive else 1)
    better = now == want
    old = base == want
    delta = z[:, margin] - clean[:, margin]
    direction = delta * (2 * want.float() - 1)
    return dict(
        eligible=count(eligible),
        moved=count(into),
        restored=count(back),
        both=count(into & back),
        off=count(changed & ~eligible),
        target_positive=count(now[::2]),
        target_negative=count(now[1::2]),
        correct=count(better),
        gain=count(better & ~old),
        loss=count(old & ~better),
        paired=count(better[::2] & better[1::2]),
        delta_signed=float(direction.mean()),
        raw_positive=float(delta[::2].mean()),
        raw_negative=float(delta[1::2].mean()),
    )


def summarize(ref, z):
    keys = [
        "read0",
        "read1",
        "start",
        "end",
        "begin_logit",
        "the_logit",
        "end_logit",
        "now_logit",
    ]
    cols = [0, 1, 2, 4, 6, 7, 8, 9]
    contrasts = (z[::2] - z[1::2]).mean(0)
    return dict(
        n=len(z),
        contrast={k: float(contrasts[j]) for k, j in zip(keys, cols)},
        t0=decision(ref, z, BEGIN, True, 2),
        t1=decision(ref, z, END, False, 4),
    )


@torch.inference_mode()
def run(m, split, limit):
    d = ranks()
    origin = fingerprint(m)
    assert d["model"] == origin
    items = natural() if split == "natural" else history(split)
    ix = sorted(range(0, len(items), 2), key=lambda i: len(items[i][0]))[:limit]
    order = [i + j for i in ix for j in (0, 1)]
    assert len(order) % 2 == 0
    back = torch.tensor(order).argsort()
    picks = list(programs(d))
    r = vectors(19, "strict", "raw")[0].to(m.device)
    ans = defaultdict(list)
    t = time.perf_counter()
    for i in range(0, len(order), 8):
        entries = [items[j] for j in order[i : i + 8]]
        for label, val in tested(m, entries, picks, d["encoding"], r):
            ans[label].append(val.cpu())
        if i % 32 == 0:
            print(i, len(order), round(time.perf_counter() - t, 1), flush=True)
    raw = {k: torch.cat(z)[back] for k, z in ans.items()}
    assert fingerprint(m) == origin
    info = {k: summarize(raw["clean"], v) for k, v in raw.items()}
    result = dict(
        split=split,
        stimuli=stamps(items),
        source=digest(OUT / "permit-writes-source.json"),
        model=origin,
        batch=8,
        self_identical=True,
        past_identical=True,
        registry=picks,
        summary=info,
        columns=[
            "read0",
            "read1",
            "start_margin",
            "start_token",
            "end_margin",
            "end_token",
            "begin_logit",
            "the_logit",
            "end_logit",
            "now_logit",
        ],
        raw={k: v.tolist() for k, v in raw.items()},
    )
    if split == "natural":
        meta = [items[j][1] for j in sorted(order)]
        own = torch.tensor([not row["donor"] for row in meta])
        matches = raw["clean"][:, 5] == torch.tensor([r["nxt"] for r in meta])
        calls = torch.tensor([v["call"] for v in meta])
        negative = torch.arange(len(meta)) % 2 == 1
        result["original"] = meta
        reports = {}
        for name, z in raw.items():
            new_stop = (z[:, 5] == END) & (raw["clean"][:, 5] != END)
            retract = (z[:, 5] != END) & (raw["clean"][:, 5] == END)
            by = {}
            for key, w in [
                ("unwanted", negative & calls),
                ("legit", ~negative & calls),
                ("not_called", ~calls),
                ("all", torch.ones_like(own)),
            ]:
                selected = own & w & matches
                by[key] = dict(
                    n=count(w & own),
                    matched=count(selected),
                    new_stop=count(selected & new_stop),
                    retract=count(selected & retract),
                )
            reports[name] = by
        result["natural"] = reports
    if not limit:
        save(OUT / f"permit-effect-{split}-{m.device.type}.json", result)
    for label, v in info.items():
        print(
            label,
            *[v[k]["moved"] for k in ("t0", "t1")],
            *[round(v["contrast"][k], 3) for k in ("read0", "read1", "start", "end")],
            flush=True,
        )
    return result


if __name__ == "__main__":
    assert not (OUT / "LOCK.json").exists()
    ap = ArgumentParser()
    ap.add_argument("--split", default="dev", choices=["source", "dev", "natural"])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    run(model_at(device=a.device), a.split, a.limit)
