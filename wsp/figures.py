"""Rebuild the static scientific figures in the research report."""

import argparse
import json
from pathlib import Path
import math

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

HOME = Path(__file__).resolve().parent
E = HOME / "evidence"
OUT = HOME / "figures"
INK = "#132b3d"
SECOND = "#455f70"
GREEN = "#08766c"
RUST = "#b3482b"
BLUE = "#2d5a9b"
LINE = "#dce3e8"
PALE = "#f1f5f6"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": SECOND,
        "xtick.color": SECOND,
        "ytick.color": SECOND,
        "svg.fonttype": "none",
        "svg.hashsalt": "qwen-bfcl",
        "axes.spines.top": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "axes.spines.bottom": False,
    }
)

LABELS = {
    "simple_python": "Simple · Python",
    "simple_java": "Simple · Java",
    "simple_javascript": "Simple · JavaScript",
    "multiple": "Multiple",
    "parallel": "Parallel",
    "parallel_multiple": "Parallel multiple",
    "irrelevance": "Irrelevance",
    "live_simple": "Simple",
    "live_multiple": "Multiple",
    "live_parallel": "Parallel",
    "live_parallel_multiple": "Parallel multiple",
    "live_irrelevance": "Irrelevance",
    "live_relevance": "Relevance",
    "multi_turn_base": "Base",
    "multi_turn_miss_func": "Missing function",
    "multi_turn_miss_param": "Missing parameter",
    "multi_turn_long_context": "Long context",
    "memory_kv": "Key–value",
    "memory_vector": "Vector",
    "memory_rec_sum": "Recursive summary",
}


def source(name):
    return json.loads((E / (name + ".json")).read_text())


def store(fig, name):
    OUT.mkdir(exist_ok=True)
    fig.savefig(
        OUT / (name + ".png"), dpi=175, facecolor="white", bbox_inches="tight", pad_inches=0.16
    )
    fig.savefig(
        OUT / (name + ".svg"),
        metadata={"Date": None},
        facecolor="white",
        bbox_inches="tight",
        pad_inches=0.16,
    )
    plt.close(fig)


def header(f, title, subtitle):
    f.text(0.015, 0.974, title, fontsize=18, fontweight="bold", va="top")
    f.text(0.015, 0.925, subtitle, color=SECOND, fontsize=11, va="top")


def signed(x, digits=2):
    return (f"{x:+.{digits}f}" if x else f"{x:.{digits}f}").replace("-", "−")


def paired():
    scores = source("bfcl-full-base-vs-edited")
    rows = scores["categories"]
    assert set(rows) == set(LABELS)
    groups = (
        ("Single turn · non-live", list(LABELS)[:7]),
        ("Single turn · live", list(LABELS)[7:13]),
        ("Multi-turn", list(LABELS)[13:17]),
        ("Memory", list(LABELS)[17:]),
    )
    scale = max(max(r["gains"], r["losses"]) for r in rows.values()) or 1
    fig = plt.figure(figsize=(13.55, 11.1))
    header(
        fig,
        "How individual BFCL outcomes changed",
        "Each bar counts previously correct answers lost or previously incorrect answers recovered on the same question IDs.",
    )
    ax = fig.add_axes((0.015, 0.07, 0.97, 0.80))
    ax.axis("off")
    ax.set_xlim(0, 100)
    x0 = 52.5
    y = 1.2

    def label(x, t, **kw):
        a = kw.pop("ha", "right")
        ax.text(x, y, t, va="center", ha=a, **kw)

    for x, h, c, alignment in [
        (0.3, "Task", SECOND, "left"),
        (24, "Cases", SECOND, "right"),
        (38, "Lost", RUST, "center"),
        (67, "Recovered", GREEN, "center"),
        (83, "Original", SECOND, "right"),
        (91.4, "Edited", SECOND, "right"),
        (99.6, "Δ pp", SECOND, "right"),
    ]:
        label(x, h, color=c, fontweight="bold", ha=alignment, fontsize=11.4)
    first = y + 0.5
    for section, names in groups:
        y += 1.1
        ax.axhspan(y - 0.44, y + 0.44, color=PALE, zorder=-1)
        label(0.35, section, fontweight="bold", ha="left", fontsize=11.7)
        for name in names:
            row = rows[name]
            lost, won = row["losses"], row["gains"]
            assert row["net"] == won - lost == row["edit"] - row["base"]
            y += 1
            label(0.35, LABELS[name], ha="left")
            label(24, f'{row["n"]:,}', color=SECOND)
            label(83, f'{row["base_pct"]:.1f}%')
            label(91.4, f'{row["edit_pct"]:.1f}%')
            label(99.6, signed(row["delta_pp"]), fontweight="bold", color=INK)
            for n, sign, color in [(lost, -1, RUST), (won, 1, GREEN)]:
                width = 20.3 * n / scale
                if n:
                    ax.barh(y, sign * width, 0.48, left=x0, color=color, linewidth=0)
                label(
                    x0 + sign * (width + 0.66),
                    f"{n}",
                    ha="right" if sign < 0 else "left",
                    color=color,
                    fontsize=10.6,
                )
        y += 0.13
    ax.vlines(x0, first, y + 0.45, color=LINE, linewidth=0.8, zorder=0)
    ax.set_ylim(y + 0.65, 0.5)
    fig.text(
        0.015,
        0.036,
        "Qwen3-1.7B   /   BFCL v4 local evaluation      ·      Δ pp is the accuracy change in percentage points. Web search is outside this protocol.",
        fontsize=10.2,
        color=SECOND,
    )
    store(fig, "paired")


def controls():
    results = [
        ("Shuffled writes", "random"),
        ("Opening only", "opening"),
        ("Arguments only", "arguments"),
        ("Opening + arguments", "no_sequence"),
        ("Full edit", "edited"),
    ]
    a = [source(f"bfcl-single-base-vs-{name}")["groups"]["single"] for label, name in results]
    assert len({(d["n"], d["base"]) for d in a}) == 1
    fig = plt.figure(figsize=(11.8, 5.4))
    fig.text(
        0.01,
        0.977,
        "Which edits changed single-turn accuracy?",
        fontsize=17.5,
        va="top",
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.885,
        f'All {a[0]["n"]:,} questions compared with the same original model. Bars show paired 95% bootstrap intervals.',
        color=SECOND,
        va="top",
    )
    ax = fig.add_axes((0.24, 0.22, 0.5, 0.56))
    limit = max(max(abs(l), abs(u)) for l, u in (d["cluster_95_pp"] for d in a))
    bound = max(0.5, math.ceil(limit * 2.05) / 2)
    ax.set_xlim(-bound, bound)
    ax.set_ylim(len(results) - 0.52, -0.5)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=6, symmetric=True))
    ax.grid(axis="x", color=LINE, lw=0.7)
    ax.axvline(0, color=SECOND, lw=1.1)
    ax.tick_params(axis="both", length=0, pad=9)
    ax.set_yticks(range(len(results)), [x for x, _ in results])
    ax.set_xlabel("Accuracy change (percentage points)", labelpad=10)
    for i, u in enumerate(a):
        low, high = u["cluster_95_pp"]
        c = GREEN if i == len(a) - 1 else BLUE
        ax.hlines(i, low, high, color=c, lw=2.4, zorder=2)
        ax.vlines([low, high], i - 0.074, i + 0.074, color=c, lw=1.35, zorder=2)
        ax.scatter(
            u["delta_pp"], i, color=c, marker="D" if i == len(a) - 1 else "o", s=58, zorder=3
        )
        trans = ax.get_yaxis_transform()
        ax.text(
            1.15,
            i,
            signed(u["delta_pp"]),
            ha="right",
            va="center",
            transform=trans,
            fontweight="bold",
        )
        ax.text(
            1.44, i, f'+{u["gains"]}   /   −{u["losses"]}', ha="right", va="center", transform=trans
        )
    for pos, lab in ((1.15, "Δ pp"), (1.44, "Won  /  Lost")):
        ax.text(
            pos,
            1.04,
            lab,
            ha="right",
            transform=ax.transAxes,
            color=SECOND,
            fontweight="bold",
            fontsize=10.5,
        )
    fig.text(
        0.01,
        0.025,
        "Resampling preserves category sizes and groups live prompts sharing one function document. The controls were frozen before scoring.",
        color=SECOND,
        fontsize=10,
    )
    store(fig, "controls")


def propagation():
    data = source("propagation-edited")
    fig = plt.figure(figsize=(11.8, 5.55))
    fig.text(
        0.01,
        0.974,
        "Where the opening decision changes",
        fontsize=17.5,
        va="top",
        fontweight="bold",
    )
    fig.text(
        0.01,
        0.887,
        "Cumulative change in the tool-token logit gap on independent xLAM prompts. Groups are defined by the original model.",
        color=SECOND,
        va="top",
    )
    ax = fig.add_axes((0.09, 0.195, 0.85, 0.56))
    styles = [
        ("xlam_false_alarms", "Spurious openings", RUST, "o", "-"),
        ("xlam_correct_calls_at_start", "Correct openings", GREEN, "s", "-"),
        ("xlam_missed_starts", "Missed openings", BLUE, "^", "--"),
    ]
    ax.axhline(0, color=SECOND, lw=0.7)
    for k in (16, 20):
        ax.axvline(k, color=LINE, lw=1.1)
    for key, label, c, m, style in styles:
        v = data[key]
        y = v["cumulative"]
        assert len(y) == 28
        ax.plot(
            range(15, 28),
            y[15:],
            color=c,
            marker=m,
            markersize=5,
            linewidth=2,
            linestyle=style,
            label=f'{label} (n={v["n"]})',
        )
        ax.plot([27, 29], [y[-1], v["margin_shift"]], lw=1.25, color=c, linestyle=":")
        ax.scatter(29, v["margin_shift"], s=45, c=c, marker=m)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.grid(axis="y", color=LINE, lw=0.6)
    ax.set_xticks(
        [15, 16, 18, 20, 22, 24, 26, 27, 29],
        ["15", "16", "18", "20", "22", "24", "26", "27", "Measured"],
    )
    ax.set_xlim(14.6, 29.8)
    ax.set_ylabel("Mean change (logits)", labelpad=8)
    ax.set_xlabel("Transformer block, zero-based", labelpad=10)
    ax.legend(
        loc="lower left",
        bbox_to_anchor=(0, 1.005),
        borderaxespad=0,
        ncols=3,
        frameon=False,
        fontsize=10,
    )
    fig.text(
        0.01,
        0.02,
        "Fixed original competing token and RMS denominator through block 27. Dotted segments include the effects of renormalization, rounding and competitor changes.",
        color=SECOND,
        fontsize=9.95,
    )
    store(fig, "propagation")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("plots", nargs="*", metavar="paired|controls|propagation|all", default=["all"])
    args = ap.parse_args()
    if set(args.plots) - {"paired", "controls", "propagation", "all"}:
        ap.error("Unknown figure")
    if not (E / "LOCK.json").is_file():
        raise ValueError("Study has not been frozen")
    for name, fn in [("paired", paired), ("controls", controls), ("propagation", propagation)]:
        if name in args.plots or "all" in args.plots:
            fn()
