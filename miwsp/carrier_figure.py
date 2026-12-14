"""Scientific figure for the fixed-prefix K/V interaction experiment."""

import numpy as np
from .figures import plt, source, commit, INK, MUTED, GRID, RUST, BLUE, TEAL
from matplotlib.ticker import MaxNLocator


def figure():
    files = source("echo-carriers")["layers"]["sources"]
    data = [source(p)["actual"] for p in files]

    def col(k):
        return np.vstack([d[k] for d in data])

    own, key, value, full = map(col, ("own", "keys", "values", "partner"))
    assert len(own) == 384
    control = source("echo-mediation-stage-restartnullbase")["summary"]
    alt = source("echo-mediation-stage-goalmenuhigh10")["summary"]
    fig = plt.figure(figsize=(13.3, 5.25))
    fig.text(
        0.019,
        0.958,
        "缓存里的同一次移植，在句末经过了什么？",
        fontsize=18,
        weight="bold",
        va="top",
    )
    fig.text(
        0.02,
        0.866,
        "384 个开发前缀。K 表示键，V 表示值。两个散点图使用单单元程序，每个点对应同一条固定重述。",
        fontsize=11.2,
        color=MUTED,
        va="top",
    )
    for i, (idx, desc, label) in enumerate(
        [
            (2, "A   句末读取方向", "读数 r"),
            (0, "B   结束词与最强竞争词的间距", "logit"),
        ]
    ):
        ax = fig.add_axes([0.058 + i * 0.31, 0.213, 0.221, 0.516])
        x = (key - own)[:, idx]
        y = (full - value)[:, idx]
        lim = max(np.max(np.abs(x)), np.max(np.abs(y))) * 1.06
        if i == 1:
            lim = 45
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim))
        ax.axhline(0, c=GRID, lw=0.85)
        ax.axvline(0, c=GRID, lw=0.85)
        ax.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.8, ls="--", zorder=0)
        reverse = x * y < 0
        for mask, color, marker in [(~reverse, BLUE, "o"), (reverse, RUST, "x")]:
            ax.scatter(
                x[mask],
                y[mask],
                color=color,
                s=15 if not mask is reverse else 21,
                alpha=0.52,
                lw=1 if marker == "x" else 0,
                marker=marker,
            )
        ax.set_title(desc, loc="left", fontsize=12, pad=10, fontweight="bold")
        if i == 0:
            ax.yaxis.set_major_locator(MaxNLocator(5, symmetric=True))
            ax.xaxis.set_major_locator(MaxNLocator(5, symmetric=True))
        else:
            ax.set_xticks(range(-40, 41, 20))
            ax.set_yticks(range(-40, 41, 20))
        ax.tick_params(labelsize=9)
        ax.set_xlabel(
            "V 保持原样时换 K 的影响（" + label + "）", fontsize=10, labelpad=4
        )
        ax.set_ylabel("V 已换时换 K 的影响", fontsize=10)
        fig.text(
            0.06 + i * 0.31,
            0.052,
            "方向反转  " + str(reverse.sum()) + " / 384",
            color=RUST,
            fontsize=11,
        )
    ax = fig.add_axes([0.736, 0.207, 0.231, 0.526])
    ax.set_title(
        "C   联合换 K、V 后的结束翻转数",
        fontsize=12,
        pad=10,
        fontweight="bold",
        loc="left",
    )
    names = [
        ("actual", "原样"),
        ("gate_only", "固定 up"),
        ("up_only", "固定 gate"),
        ("clamp", "固定乘积"),
        ("product_only", "只动乘积"),
        ("remove", "清零乘积"),
    ]
    for j, entry in enumerate((control, alt)):
        y = np.arange(len(names))[::-1] + (0.14 if not j else -0.14)
        a = np.array([entry[t]["flipped"] for t, desc in names])
        c = BLUE if not j else TEAL
        ax.barh(y, a, 0.23, color=c, label="单单元" if not j else "双单元")
        for loc, u in zip(y, a):
            ax.text(u + 4, loc, str(u), ha="left", va="center", fontsize=8.4, color=INK)
    ax.set_xlim(0, 238)
    ax.set_ylim(-0.55, len(names) - 0.5)
    ax.set_xticks([0, 50, 100, 150, 200])
    ax.tick_params(labelsize=9)
    ax.set_yticks(np.arange(len(names))[::-1], [d for k, d in names], fontsize=10)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.5)
    ax.legend(
        ncol=2, bbox_to_anchor=(0, -0.096), frameon=False, loc="upper left", fontsize=10
    )
    commit(fig, "delayed-stop")


if __name__ == "__main__":
    figure()
