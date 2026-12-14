"""Static scientific panels compiled from archived measurements."""

from pathlib import Path
import json
import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle

HOME = Path(__file__).resolve().parent
ROOT = HOME / "figures"
INK = "#193047"
MUTED = "#476174"
TEAL = "#006f64"
RUST = "#ad4027"
BLUE = "#3b5c9a"
GRID = "#ccd8df"
PALE = "#f1f6f8"
plt.rcParams.update(
    {
        "font.family": ["Noto Sans CJK JP", "DejaVu Sans"],
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "svg.fonttype": "path",
        "svg.hashsalt": "causal-1",
        "axes.spines.top": False,
        "axes.spines.bottom": False,
        "axes.spines.left": False,
        "axes.spines.right": False,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
    }
)


def source(name):
    return json.loads((HOME / "evidence" / (name + ".json")).read_text())


def title(fig, name, context):
    fig.text(0.021, 0.97, name, fontsize=19, ha="left", va="top", weight="bold")
    fig.text(0.021, 0.886, context, fontsize=11.8, ha="left", va="top", color=MUTED)


def commit(fig, name):
    ROOT.mkdir(exist_ok=True)
    fig.savefig(ROOT / (name + ".png"), dpi=150)
    fig.savefig(ROOT / (name + ".svg"), metadata={"Date": None})
    plt.close(fig)


def read_effect():
    a = source("read-if-source-0")["layers"]
    r = source("routing-if-dev-0")["layers"]
    rows = []
    for i in (19, 21, 23, 24):
        for h in (12, 13) if i == 21 else (6, 7):
            v = a[str(i)]["head" + str(h)]
            t = r[str(i)][str(h)]
            cells = [t["allocation"][k] for k in "qkv"]
            change = t["arms"]["qkv"]["fixed"][0]
            assert abs(sum(cells) - change) < 1e-4
            rows.append((f"{i}.{h}", v["auc"], change, *cells))
    fig = plt.figure(figsize=(11.6, 6.45))
    title(
        fig,
        "同样能读出条件，交换后却可能朝相反方向变化",
        "24 对开发请求只改动返回值中的一个词元。每组两头共享键和值，分别替换一个头的完整输出。",
    )
    top = 0.764
    bottom = 0.175
    dy = (top - bottom) / len(rows)
    for j in (0, 2):
        fig.add_artist(
            Rectangle(
                (0.018, top - dy * (j + 1) * 2),
                0.964,
                2 * dy,
                facecolor=PALE,
                edgecolor="none",
                transform=fig.transFigure,
                zorder=-3,
            )
        )
    for x, text in [
        (0.06, "层.头"),
        (0.17, "读出 AUC"),
        (0.491, "输出差变化（logits）"),
        (0.766, "查询 Q"),
        (0.86, "键 K"),
        (0.95, "值 V"),
    ]:
        fig.text(x, top + 0.025, text, ha="center", va="bottom", weight="bold")
    ax = fig.add_axes([0.257, bottom, 0.457, top - bottom])
    ax.patch.set_alpha(0)
    ax.set(
        ylim=(len(rows) - 0.5, -0.5),
        xlim=(-7.3, 10.5),
        yticks=[],
        xticks=[-6, -3, 0, 3, 6, 9],
    )
    ax.set_axisbelow(True)
    ax.grid(axis="x", color=GRID, lw=0.65)
    ax.axvline(0, color=MUTED, lw=1.1)
    for j, (name, auc, delta, *cells) in enumerate(rows):
        y = top - dy * (j + 0.5)
        fig.text(0.06, y, name, ha="center", va="center", weight="bold")
        fig.text(0.17, y, f"{auc:.3f}", ha="center", va="center")
        ax.barh(j, delta, height=0.38, color=RUST if delta < 0 else TEAL)
        ax.text(
            delta + (0.22 if delta >= 0 else -0.22),
            j,
            f"{delta:+.2f}",
            ha="left" if delta >= 0 else "right",
            va="center",
            size=10,
        )
        for x, s in zip((0.766, 0.86, 0.95), cells):
            fig.text(x, y, f"{s:+.2f}", ha="center", va="center", size=10.4)
    fig.text(
        0.021,
        0.054,
        "正数表示向供体决策移动。右三列是六种加入顺序下的平均边际效应，合计等于该头的互换效应。",
        color=MUTED,
        size=10.5,
    )
    commit(fig, "read-effect")


def interchange():
    data = source("ep-test")["report"]
    n = sum(a["arms"]["base"]["n"] for a in data.values())

    def ok(k):
        return sum(a["arms"][k]["ok"] for a in data.values())

    assert n == 384
    labels = [
        ("flip_result", "改实际返回值"),
        ("flip_request", "改待比较的值"),
        ("flip_clause", "反转行动条件"),
        ("both", "返回值和条件同时反转"),
        ("family", "换服务，保持真值角色"),
    ]
    cols = [
        ("E", "只换相等性 E"),
        ("P", "只换极性 P"),
        ("G", "只换共同偏移"),
        ("EP", "同时换 E 和 P"),
    ]
    fig = plt.figure(figsize=(10.7, 5.7))
    title(
        fig,
        "两个读数分别控制判等和条件方向",
        f"第 17 层两个单元使用真实 BF16 权重。在 {n} 个开发决定中，原模型正确 {ok('base')} 个，编辑后正确 {ok('edited')} 个。",
    )
    top = 0.743
    left = 0.289
    dx = 0.172
    dy = 0.109
    for k, (_, name) in enumerate(cols):
        fig.text(
            left + (k + 0.5) * dx,
            top + 0.019,
            name,
            ha="center",
            va="bottom",
            weight="bold",
        )
    fig.text(0.023, top + 0.019, "供体与原输入的差别", va="bottom", weight="bold")
    for j, (variant, label) in enumerate(labels):
        y = top - dy * (j + 1)
        fig.text(0.023, y + dy / 2, label, va="center", ha="left", size=11.5)
        for k, (component, _) in enumerate(cols):
            x = left + k * dx
            val = ok(variant + "_" + component)
            retained = val / n
            col = BLUE if retained > 0.5 else RUST
            fig.add_artist(
                Rectangle(
                    (x, y),
                    dx - 0.004,
                    dy - 0.006,
                    transform=fig.transFigure,
                    facecolor=col,
                    alpha=0.07 + 0.19 * abs(2 * retained - 1),
                    edgecolor="none",
                )
            )
            fig.text(
                x + dx / 2,
                y + dy / 2,
                str(val),
                ha="center",
                va="center",
                weight="bold",
                size=14,
            )
    fig.text(
        0.023,
        0.103,
        "格内是仍符合原请求的数量。橙色表示多数已反转，蓝色表示多数仍保留。",
        size=10.8,
        color=MUTED,
    )
    fig.text(
        0.023,
        0.044,
        "同一行的其他信号仍取自原输入。两个真值同时反转时，乘积的符号保持不变。",
        size=10.8,
        color=MUTED,
    )
    commit(fig, "interchange")


if __name__ == "__main__":
    read_effect()
    interchange()
