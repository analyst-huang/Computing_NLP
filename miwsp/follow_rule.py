"""Directly promote a requested second operation on an unconditional instruction.

Only construction prompts are used for weight arithmetic. First test what
the native residual already contains, at the boundary after one tool result.
"""

from argparse import ArgumentParser
from functools import lru_cache
from collections import defaultdict
from .common import OUT, torch, save, digest
from .next_task import cache, LAYERS
from .echo_read import background, mean, L
from .geometry import conditional, spectrum
from .echo_turn import BEGIN
from .round8 import set_cell
from .native import samples
from .directions import guard_means

# Next unused L27 cells by worst observed RMS on construction backgrounds.
CELLS = [44, 2708]


@lru_cache(maxsize=6)
def stored(split, tag="base", device="cpu"):
    return torch.load(cache(split, tag, device), map_location="cpu", weights_only=True)


@lru_cache(maxsize=24)
def groups(split, l, tag="base", device="cpu"):
    d = stored(split, tag, device)
    data = d["x" + str(l)].float()
    out = defaultdict(list)
    for k, row in zip(d["labels"], data, strict=True):
        out[k].append(row)
    return {k: torch.stack(z) for k, z in out.items()}


def class_of(kind):
    return kind.split("_")[1]


GO = {"0yes", "1yes", "direct", "after"}
END = {"0no", "1no", "denied", "ask", "report"}


def prep(l, which):
    states = groups("source", l)
    yes, no, omit = set(GO), set(END), {"test", "menu"}
    if which == "lexical":
        yes = {"0yes", "1yes"}
        no = {"0no", "1no"}
        omit = set()
    elif which == "direct":
        yes = {"direct", "after"}
    elif which == "new":
        yes.remove("after")
    elif which == "menu":
        yes.add("menu")
        omit.remove("menu")
    elif which == "all":
        omit = set()
    elif which == "pure":
        no = set()
        omit = {"test", "menu", *END}
    else:
        assert which == "strict"
    return tuple(
        [v.mean(0) for k, v in states.items() if class_of(k) in selected]
        for selected in [yes, no, omit]
    )


@lru_cache(maxsize=12)
def negative(l):
    if l == 27:
        return list(background())
    # Sites used only for diagnostic reads.
    return list(guard_means(l, "ln2")) + [x.mean(0) for x in samples(l, "ln2").values()]


@lru_cache(maxsize=1)
def more_controls():
    from .broad_logic import cached
    from .directions import inputs

    rows = []
    for group in (
        "role-source",
        "shift-source",
        "vary-source",
        "permission-source",
        "clause-source",
        "lex-source",
        "all-source",
        "catalog-source",
        "op_start_source",
    ):
        cs, x = cached(group)
        by = defaultdict(list)
        for c, y in zip(cs, x["27_ln2"], strict=True):
            by[(c.group, bool(c.calls))].append(y.float())
        rows.extend(mean(v) for v in by.values())
    for v in inputs(27, "ln2", [f"cube-source-{j}" for j in range(4)]):
        rows.extend(v[i::2].mean(0) for i in (0, 1))
    return rows


@lru_cache(maxsize=24)
def vectors(l, which, mode):
    extra = which.startswith("safe")
    plus, minus, off = prep(l, which.removeprefix("safe"))
    guard = negative(l) + (more_controls() if extra else [])
    # Unit response in target contexts. Null on non-actions, conditional
    # controls (when requested) and known previous position classes.
    spec = spectrum(l)

    def axis(v, rest):
        p = mean(v)
        return conditional(p, rest + [z - p for z in v[:-1]], spec, mode)

    r = axis(plus, minus + off + guard)
    t = axis(plus + minus, off + guard)
    u = axis(plus + minus + off + guard, [])
    assert max(float(abs(x @ r - 1)) for x in plus) < 1e-3
    assert max(float(abs(x @ r)) for x in guard + minus + off) < 1e-3
    return r, t, u


def signed_auc(x, y):
    d = x[:, None] - y[None]
    return float(((d > 0).float() + 0.5 * (d == 0).float()).mean())


def diagnose(l, x):
    label = x["labels"]
    v = x["x" + str(l)].float()
    target = torch.tensor(x["targets"])
    start = x["start"][:, 1] == BEGIN
    table = {}
    for which in ["lexical", "new", "direct", "strict", "menu", "all", "pure"]:
        for mode in ("raw", "soft512"):
            if mode == "soft512" and l != L:
                continue
            r, t, u = vectors(l, which, mode)
            y = v @ r
            which_ = which + "_" + mode
            groups_ = {}
            for k in sorted(set(map(class_of, label))):
                sel = torch.tensor([class_of(c) == k for c in label])
                h = y[sel]
                true = target[sel]
                std = float(h.std())
                groups_[k] = dict(
                    n=len(h),
                    score=float(h.mean()),
                    sd=std,
                    call=int(start[sel].sum()),
                    want=int(true.sum()),
                    err=int((true != start[sel]).sum()),
                    above=int((h > 0.6 * (v[sel] @ u)).sum()),
                    above_on_skip=int(((h > 0.6 * (v[sel] @ u)) & ~start[sel]).sum()),
                    position=float((v[sel] @ t).mean()),
                    control=float((v[sel] @ u).mean()),
                )
            idx = torch.arange(576).reshape(-1, 8)[:, :4].reshape(-1, 2)
            p, n = idx.T
            pred = start[p] & ~start[n]
            yes, no = y[p], y[n]
            wrong = ~pred
            table[which_] = dict(
                norm=float(r.norm()),
                role=groups_,
                n=len(p),
                both=int(pred.sum()),
                auc=signed_auc(yes, no),
                ordered=int((yes > no).sum()),
                ordered_on_errors=int(((yes > no) & wrong).sum()),
                auc_on_errors=(
                    signed_auc(yes[wrong], no[wrong]) if wrong.any() else None
                ),
            )
    return table


@lru_cache(maxsize=2)
def writes(m):
    d = stored("source")
    g = m.model.norm.weight.double()
    y = m.lm_head.weight
    target = y[BEGIN].double() * g
    counts = torch.bincount(d["rivals"].flatten(), minlength=m.config.vocab_size)
    counts[BEGIN] = 0
    top = counts.argsort(descending=True, stable=True)
    output = {}
    for n in (16, 96):
        assert counts[top[n - 1]] > 0
        z = y[top[:n]].double() * g
        x = target - z.mean(0)
        _, s, w = torch.linalg.svd(z - z.mean(0), full_matrices=False)
        b = w[s > s[0] * 1e-9]
        q = x - (x @ b.T) @ b
        v = q / (x @ q)
        assert ((target - z) @ v - 1).abs().max() < 1e-6
        output[n] = v
    rms = (d["mid"] + d["out"]).float().square().mean(1).sqrt()
    return output, float(rms.median())


@lru_cache(maxsize=1)
def plans(m):
    assert m.device.type == "cpu"
    out = {}
    dirs, rms = writes(m)
    for kind in (
        "strict",
        "menu",
        "direct",
        "new",
        "pure",
        "safestrict",
        "safemenu",
        "safenew",
    ):
        r, t, u = vectors(27, kind, "soft512")
        for key, cut, gain, write in [
            ("p", 0.60, 14, 96),
            ("q", 0.40, 20, 96),
            ("s", 0.75, 20, 96),
            ("h", 0.60, 28, 96),
            ("low", 0.60, 7, 96),
            ("n", 0.60, -14, 96),
            ("b", 0.60, 14, 16),
            ("fast", 0.25, 14, 96),
            ("v", 0.5, 20, 96),
            ("a", 0.6, 20, 96),
            ("d", 0.5, 14, 96),
            ("x", 0.6, 14, 96),
            ("z", 0.5, 28, 96),
            ("high", 0.5, 36, 96),
            ("top", 0.6, 36, 96),
        ]:
            v = (dirs[write] * (rms * gain / 8)).float()
            factor = 2 ** round(0.5 * float(torch.log2(v.norm() / t.norm())))
            tag = "advance" + kind + key
            terms = []
            for sign, cell in zip((1.0, -1.0), CELLS):
                caution = {
                    "v": 0.5,
                    "a": 0.5,
                    "d": 1.0,
                    "x": 1.0,
                    "z": 1.0,
                    "high": 1.0,
                    "top": 1.0,
                }.get(key, 0.0)
                drive = (
                    (r - cut * u) if not caution else (r - cut * u + caution * (t - u))
                )
                g = 36 * drive + 4 * sign * u
                terms += set_cell(
                    m, 27, cell, g, t * factor, sign * v / factor, tag + str(cell)
                )
            out[tag] = terms
    return out


if __name__ == "__main__":
    ap = ArgumentParser()
    ap.add_argument(
        "--splits", nargs="+", choices=["source", "dev"], default=["source", "dev"]
    )
    ap.add_argument("--names", nargs="+", default=["base", "stage-send"])
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    torch.set_num_threads(4)
    assert not (OUT / "LOCK.json").exists()
    for split in a.splits:
        for tag in a.names:
            obs = stored(split, tag, a.device)
            rows = {l: diagnose(l, obs) for l in LAYERS}
            diag = {"cache": digest(cache(split, tag, a.device)), "layers": rows}
            save(OUT / f"follow-{split}-{a.device}-{tag}.json", diag)
            print(
                split,
                tag,
                [
                    (l, t["strict_raw"]["both"], round(t["strict_raw"]["auc"], 3))
                    for l, t in rows.items()
                ],
                flush=True,
            )
