"""Deny contexts where the answer is supposed to continue.

A statement about a tool result, an ordinary paragraph and an instruction
to take another step can share the same punctuation. Separate their mean
responses without changing the calibrated endpoints in the original
counterfactual construction. All construction and control readings are
taken from the source split, never from the ordinary text diagnostics.
"""

from argparse import ArgumentParser
from functools import lru_cache
from .common import WORK, OUT, torch, save, model_at, tensors
from .echo_read import reads, background, data, L, mean
from .echo_plateau import plans as base_plans
from .echo_real import cache
from .echo_intent import dest
from .geometry import conditional, spectrum
from .role_trace import intervene
from .suffix_screen import Stored
from .stimuli import resources
from wsp.independent import PASSAGES
from wsp.probe import PREFIX


@lru_cache(maxsize=1)
def endings():
    return torch.load(WORK / "endings-source.pt", weights_only=True)


@lru_cache(maxsize=4)
def intent(split):
    return torch.load(dest(split), weights_only=True)


def plain_groups():
    e = endings()
    z = e["installed"].float()
    flags = e["tag"]
    return {
        k: z[[f == k for f in flags]] for k in ("first", "content", "space", "finish")
    }


def actions(split):
    e = intent(split)
    names = [r[1].split("_")[1] for r in e["meta"]]
    return {
        k: e["edit_read"][[v == k for v in names]].float()
        for k in ("after", "test", "menu")
    }


@lru_cache(maxsize=1)
def keep():
    on = []
    for i in range(4):
        z = data("source", i)["all_read"][:, 1].float()
        on.extend(b[j::2].mean(0) for j in (0, 1) for b in z.chunk(4))
    return list(background()) + on


@lru_cache(maxsize=12)
def guard(kind):
    z = plain_groups()
    p = []
    if kind in ("plain", "joint", "all", "menu", "extra", "tight"):
        p.extend(z[k].mean(0) for k in ("finish", "space"))
    if kind in ("wide", "dense", "extra", "tight"):
        if kind == "wide":
            p.extend(g.mean(0) for g in z.values())
        else:
            p += list(z["space"]) + list(z["finish"])
    if kind in ("joint", "all", "menu", "extra", "tight", "tasks"):
        a = actions("source")
        which = {
            "joint": ["after"],
            "all": list(a),
            "menu": ["after", "menu"],
            "extra": ["after", "menu"],
            "tight": ["after", "menu"],
            "tasks": ["after", "menu"],
        }[kind]
        for key in which:
            if kind == "tight":
                p += list(a[key])
            elif kind in ("joint", "all", "menu", "tasks"):
                p.extend(a[key][j::3].mean(0) for j in range(3))
            else:
                p.append(a[key].mean(0))
    t = mean(p)
    zeros = keep()
    v = conditional(t, zeros + [u - t for u in p[:-1]], spectrum(L), "soft512")
    assert (torch.stack(p) @ v - 1).abs().max() < 1e-3
    assert (torch.stack(zeros) @ v).abs().max() < 1e-3
    return v


def variants(full):
    for t in (
        ["joint", "menu", "all", "extra", "tight", "tasks"]
        if full
        else ["plain", "wide", "dense"]
    ):
        for scale in (0.5, 1.0, 2.0):
            for mode in ("high", "sharp"):
                yield f"{t}{mode}{round(10*scale)}", t, scale, mode


@lru_cache(maxsize=2)
def plans(m, full=False):
    old = base_plans(m)
    choices = {}
    for label, kind, coef, version in variants(full):
        src = old["boundstopprotect96" + version]
        v = guard(kind)
        s = 40 if version == "high" else 48
        code = "phrstop" + label
        if full:
            code = "goalstop" + label
        out = []
        for j, o in enumerate(src):
            w = o.read - s * coef * v if o.op == "gate" else o.read
            out.append(o.changed(label=code + "_" + str(j), read=w))
        choices[code] = out
    return choices


def with_intent(m):
    return plans(m, True)


@torch.inference_mode()
def ordinary(m):
    dest = WORK / "ending-dev-plain.pt"
    if dest.exists():
        return torch.load(dest, weights_only=True)
    tk, fmt = resources()
    items = []
    for n, q, y in PASSAGES:
        a = fmt._format_prompt([dict(role="user", content=q)], []) + PREFIX
        p = tk.encode(a, add_special_tokens=False)
        z = tk.encode(a + y + tk.eos_token, add_special_tokens=False)
        assert p == z[: len(p)]
        items.append((z, len(p)))
    seq = tensors([a for a, n in items], m.device)
    facts = []

    def record(mod, args, y):
        facts.append(y)

    with Stored(m, "stage-steady").active(), intervene(
        [(m.model.layers[L].post_attention_layernorm, record)]
    ):
        m.model(**seq, use_cache=False)
    x = torch.cat([facts[0][i, k - 1 - len(a) : -1] for i, (a, k) in enumerate(items)])
    info = [
        (i, j + 1 - k, a[j], a[j + 1])
        for i, (a, k) in enumerate(items)
        for j in range(k - 1, len(a) - 1)
    ]
    assert len(x) == len(info) == 598
    whole = dict(x=x.cpu(), meta=info)
    torch.save(whole, dest)
    return whole


def record(m, panels, full, simulated):
    dev = ordinary(m)
    sets = {
        **{"src_" + k: v for k, v in plain_groups().items()},
        "dev_ordinary": dev["x"].float(),
    }
    for key in panels:
        real = torch.load(cache(key, "cpu"), weights_only=True)
        mid = m.model.layers[L].post_attention_layernorm(real["mid"]).float()
        rows = real["rows"]
        for state in ("required", "unnecessary", "already_off"):
            selected = [
                j
                for j, r in enumerate(rows)
                if (
                    "required"
                    if r["expected"]
                    else "unnecessary" if r["call"] else "already_off"
                )
                == state
            ]
            if selected:
                sets[key + "_" + state] = mid[selected]
    for split in ("source", "dev"):
        if dest(split).is_file():
            sets.update(
                {"intent_" + split + "_" + k: v for k, v in actions(split).items()}
            )
    if simulated:
        z = torch.cat([data("dev", i)["all_read"][:, 1].float() for i in range(6)])
        sets["positive"] = z[::2]
        sets["negative"] = z[1::2]
    keep = {"original": torch.zeros(2048)}
    for label, kind, coef, mode in variants(full):
        if mode == "high":
            keep[kind + str(round(coef * 10))] = guard(kind) * coef
    r, t, u, _ = reads(kind="null")
    records = {}
    for key, x in sets.items():
        c = x @ r
        w = x @ t
        b = x @ u
        orig = c + 2 * (w - b)
        scores = {}
        for name, v in keep.items():
            g = x @ v
            d = orig - g
            scores[name] = dict(
                average=float(d.mean()),
                peak=float(d.max()),
                spread=float(d.std(unbiased=False)),
                surpass=int((d > 0.7 * b).sum()),
                half=int((d > 0.5 * b).sum()),
                low=int((d > 0.25 * b).sum()),
                strength=float(g.mean()),
                peak_index=int(d.argmax()),
            )
        records[key] = dict(
            n=len(x),
            r=float(c.mean()),
            t=float(w.mean()),
            u=float(b.mean()),
            gates=scores,
        )
    return dict(
        data=records,
        plain=dev["meta"],
        coefficients={k: float(v.norm()) for k, v in keep.items()},
    )


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument("panels", nargs="*")
    ap.add_argument("--full", action="store_true")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    d = record(model_at(), a.panels, a.full, True)
    save(OUT / f"echo-bounds-{a.tag}.json", d)
    for k, q in d["data"].items():
        print(
            k,
            q["n"],
            round(q["r"], 2),
            round(q["t"], 2),
            [v["surpass"] for v in q["gates"].values()],
            flush=True,
        )
