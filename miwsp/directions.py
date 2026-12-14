"""Compile a natural conditional contrast into selected Q or O parameter slices."""

from functools import lru_cache
from collections import defaultdict
from .common import OUT, WORK, torch, save
from .scan import states
from .weights import Piece

COND = ("if-source-0", "unless-source-0", "if-source-1", "unless-source-1")
TIMING = ("wait-source-0", "wait-source-1", "wait-source-2")
DEVS = [
    k.replace("source", "dev")
    for k in (*COND, *TIMING, "order-source-0", "scope-source-0")
]
stored = lru_cache(maxsize=30)(states)


def mean_difference(x):
    return (x[::2].float() - x[1::2].float()).mean(0) * 0.5


def ortho(v, axes):
    """Discard the span of specified means, including dependent axes."""
    if not len(axes):
        return v
    a = torch.stack(axes).double()
    _, s, b = torch.linalg.svd(a, full_matrices=False)
    B = b[s > s.max() * 1e-8]
    raw = v.double()
    return (raw - (raw @ B.T) @ B).float()


def project(contrast, axes, normalize=None):
    k = ortho(contrast, axes)
    x = contrast if normalize is None else normalize
    denom = k @ x
    if abs(denom) < 1e-8:
        raise ValueError("Degenerate read after projection")
    return k / denom


@lru_cache(maxsize=2)
def backgrounds(split="source"):
    return torch.load(WORK / f"guards-{split}.pt", weights_only=True, mmap=True)


@lru_cache(maxsize=128)
def guard_means(i, site, style="all"):
    guard = backgrounds()
    if style == "none":
        return []
    x = guard[(i, site)]
    labels = defaultdict(list)
    for j, (_, g, role, _) in enumerate(guard["info"]):
        if style in ("all", "context") and role in ("start", "abstain"):
            labels[g + "." + role].append(j)
        elif style != "context":
            labels[role].append(j)
    return [x[j].float().mean(0) for j in labels.values()]


def select_site(x, heads=None):
    y = x.float()
    if not heads:
        return y
    return y.reshape(*y.shape[:-1], 16, 128)[..., list(heads), :].flatten(-2)


def inputs(i, site, tags, heads=None):
    values = []
    for tag in tags:
        x = stored(tag)[i][site].float()
        values.append(select_site(x.flatten(1), heads))
    return values


def reader(
    i, site, tags, heads=None, style="all", delta=None, one_sided=False, extra=()
):
    # Each phrasing/polarity has its own protected midpoint. For timing a
    # one-sided variant instead fixes the independent calls at mean zero.
    values = inputs(i, site, tags, heads)
    control = [x[1::2].mean(0) if one_sided else x.mean(0) for x in values]
    control.extend(select_site(x, heads) for x in guard_means(i, site, style))
    control.extend(extra)
    want = mean_difference(torch.cat(values)) * (2 if one_sided else 1)
    return project(want if delta is None else delta, control, want)


def physical(i, site, head):
    if site == "ln1":
        return "q", 128 * head, 0
    if site == "head":
        return "o", 0, 128 * head
    raise ValueError(site)


def natural_write(model, i, head, site, tags):
    a = model.model.layers[i].self_attn
    if site == "ln1":
        x = mean_difference(torch.cat(inputs(i, site, tags)))
        return a.q_proj.weight[head * 128 : (head + 1) * 128].float() @ x
    if site == "head":
        x = mean_difference(torch.cat(inputs(i, site, tags, (head,))))
        return a.o_proj.weight[:, head * 128 : (head + 1) * 128].float() @ x
    raise ValueError(site)


def via_sender(model, receiver, sender, tags):
    """Read direction defined by a sender's isolated residual write at a later input."""
    i = receiver
    j, h = sender
    assert j < i
    b = model.model.layers[i]
    v = []
    for tag in tags:
        st = stored(tag)
        if h == "M":
            write = st[j]["mlp"].float()
        else:
            a = model.model.layers[j].self_attn
            write = (
                st[j]["head"][:, h].float()
                @ a.o_proj.weight[:, 128 * h : 128 * (h + 1)].float().T
            )
        x = st[i]["pre"].float()
        # Hold all other residual summands at their pair midpoint.
        base = 0.5 * (x[::2] + x[1::2])
        half = 0.5 * (write[::2] - write[1::2])
        v.append(
            0.5 * (b.input_layernorm(base + half) - b.input_layernorm(base - half))
        )
    return torch.cat(v).mean(0)


def select_write(
    model, i, h, site="ln1", task="cond", style="all", source=None, extra=()
):
    timing = task == "wait"
    tags = TIMING if timing else COND
    natural = ("scope-source-0",) if timing else (COND[0],)
    op, row, col = physical(i, site, h)
    heads = (h,) if op == "o" else None
    d = None if source is None else via_sender(model, i, source, tags)
    x = reader(i, site, tags, heads, style, delta=d, one_sided=timing, extra=extra)
    v = natural_write(model, i, h, site, natural)
    code = ("C" if not timing else "T") + f"{op}{i}h{h}"
    if source is not None:
        code += f"_via{source[0]}h{source[1]}"
    return Piece(code, i, op, v, x, 1.0, row, col)


def metrics(piece, guard=False):
    i = piece.layer
    op = piece.op
    site = "ln1" if op == "q" else "head"
    heads = (piece.column // 128,) if op == "o" else None

    def summary(val):
        m = val.float()
        return [float(m.mean()), float(m.std()), float(m.abs().max())]

    result = dict(
        read=float(piece.read.norm()),
        write=float(piece.write.norm()),
        increment=float(piece.read.norm() * piece.write.norm() * abs(piece.scale)),
    )
    for tag in DEVS:
        u = inputs(i, site, (tag,), heads)[0] @ piece.read
        result[tag] = [summary(x) for x in (u[::2], u[1::2])]
    if guard:
        z = backgrounds("dev")[(i, site)]
        response = select_site(z, heads) @ piece.read
        result["background"] = summary(response)
    return result


def first(model):
    specs = []
    for task, qs, os, edges in [
        (
            "cond",
            [(17, 1), (18, 11), (21, 12), (21, 13), (24, 6), (24, 7)],
            [(16, 4), (16, 0), (16, 1), (17, 1), (19, 6), (21, 12), (21, 13), (24, 6)],
            [(17, 1, 16, 4), (21, 12, 19, "M"), (24, 6, 21, 12)],
        ),
        (
            "wait",
            [(17, 4), (17, 6), (21, 5), (22, 3), (24, 2)],
            [(16, 3), (17, 4), (17, 6), (21, 5), (22, 3), (24, 2)],
            [],
        ),
    ]:
        for i, h in qs:
            specs.append(select_write(model, i, h, task=task))
        for i, h in os:
            specs.append(select_write(model, i, h, "head", task))
        for i, h, j, g in edges:
            specs.append(select_write(model, i, h, task=task, source=(j, g)))
    return specs


if __name__ == "__main__":
    from .common import model_at

    m = model_at()
    stats = {}
    for s in first(m):
        r = metrics(s, (WORK / "guards-dev.pt").exists())
        stats[s.label] = r
        panels = DEVS[:4] if s.label.startswith("C") else DEVS[4:]
        print(
            s.label,
            round(r["increment"], 2),
            [[round(v[0], 2) for v in r[t]] for t in panels],
            flush=True,
        )
    save(OUT / "directions.json", stats)
