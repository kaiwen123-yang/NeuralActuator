"""Draw the D54 CUDA/MPS observation from sanitized phase summaries."""
import csv
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
from matplotlib import font_manager, pyplot as plt
from matplotlib.ticker import MaxNLocator


OUT = Path(__file__).resolve().parents[1] / "reports/server96/parallel/mixing-20261212"
PHASES = {
    "old6": "原六路",
    "old5": "原五路",
    "p1_startup": "新 P1 编译",
    "p1_6": "新 P1 训练",
    "p1_5": "旧 U1 退出后",
    "u1_startup": "U1 诊断编译",
    "new6": "新六路",
}
LONG = ("old6", "old5", "new6")
JOBS = {"W1": "#2258A3", "F1": "#00847D", "F2": "#CF652D", "U2": "#7853A8"}
INK, GRAY, GRID = "#122F45", "#486376", "#DCE6ED"


def style():
    for font in ("msyh.ttc", "msyhbd.ttc"):
        font_manager.fontManager.addfont(Path("C:/Windows/Fonts") / font)
    plt.rcParams.update({
        "font.family": "Microsoft YaHei", "font.size": 11, "text.color": INK,
        "axes.spines.top": False, "axes.spines.right": False, "axes.spines.left": False,
        "axes.edgecolor": GRID, "axes.unicode_minus": False, "axes.axisbelow": True,
        "xtick.color": GRAY, "ytick.color": GRAY, "xtick.major.size": 0, "ytick.major.size": 0,
    })


def duration(row):
    seconds = round(float(row["seconds"]))
    minutes, rest = divmod(seconds, 60)
    return (f"{minutes} 分钟" if minutes else "") + (f" {rest} 秒" if rest else "")


def draw(rows):
    style()
    fig = plt.figure(figsize=(15, 10.5), facecolor="white")
    fig.text(.049, .941, "D54   /   CUDA 独立进程与 MPS 客户端混跑时的训练速度",
             fontsize=22, weight="bold")
    fig.text(.050, .902, "2026 年 12 月 12 日    ·    七个时段按先后排列，横轴等距。每组下方依次列出独立 CUDA 进程数 + MPS 客户端数、观测时长。",
             fontsize=11.6, color=GRAY)
    fig.text(.050, .835, "同一批四项训练的普通轮耗时中位数（秒）", fontsize=15, weight="bold")
    ax = fig.add_axes([.069, .505, .903, .283])
    ax.grid(axis="y", color=GRID, linewidth=.8)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
    peak = 0
    for j, (code, color) in enumerate(JOBS.items()):
        xs = [i + (j - 1.5) * .202 for i in range(len(PHASES))]
        values = [float(rows[p][code + "_s"]) if rows[p][code + "_s"] not in ("NA", "", "None")
                  else math.nan for p in PHASES]
        ax.bar(xs, values, width=.18, color=color, label=code)
        for x, v in zip(xs, values):
            valid = math.isfinite(v)
            peak = max(peak, v) if valid else peak
            ax.annotate(f"{v:.1f}" if valid else "—", (x, v if valid else 0),
                        xytext=(0, 4), textcoords="offset points", ha="center", fontsize=9.3)
    ax.set_ylim(0, peak * 1.16)
    ax.set_xlim(-.54, len(PHASES) - .46)
    ax.set_xticks(range(len(PHASES)), [
        f"{label}\n{rows[p]['direct']} + {rows[p]['mps']}\n{duration(rows[p])}"
        for p, label in PHASES.items()
    ], linespacing=1.42)
    ax.tick_params(axis="x", pad=9)
    ax.legend(loc="lower right", bbox_to_anchor=(1, 1.12), frameon=False,
              ncol=4, handlelength=1, handletextpad=.55, columnspacing=1.55, borderaxespad=0)

    fig.text(.050, .353, "长时段训练吞吐（万仿真子步 / 小时）", fontsize=15, weight="bold")
    sub = fig.add_axes([.143, .145, .808, .171])
    sub.grid(axis="x", color=GRID, linewidth=.8)
    sub.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    sub.spines["bottom"].set_visible(False)
    sub.set_yticks(range(3), [f"{PHASES[p]}   {rows[p]['direct']} + {rows[p]['mps']}" for p in LONG])
    sub.set_ylim(2.5, -.5)
    sub.tick_params(axis="y", pad=12)
    sub.tick_params(axis="x", pad=5)
    for offset, key, label, color in [
        (-.18, "total", "全部在训任务", "#236499"),
        (.18, "shared", "共同四项 W1、F1、F2、U2", "#16857E"),
    ]:
        values = [float(rows[p][key + "_substeps_per_hour"]) / 10000 for p in LONG]
        bars = sub.barh([i + offset for i in range(3)], values, height=.315, color=color, label=label)
        sub.bar_label(bars, labels=[f"{v:,.1f}" for v in values], padding=7, fontsize=10.5)
    sub.margins(x=.12)
    sub.legend(loc="lower right", bbox_to_anchor=(1.025, 1.15), frameon=False, ncol=2,
               handlelength=1, handletextpad=.55, columnspacing=1.55, borderaxespad=0)
    fig.text(.050, .067, "吞吐按各任务训练事件数 × 批量 × 滚动长度 × 每步仿真子步数折算，仅比较三个长时段，计时包含验证和测试。",
             fontsize=10.6, color=GRAY)
    fig.text(.050, .036, "共同四项在比较期间各自保持原进程和训练窗口。任务组合与部分软件版本也有变化，观测结果不能单独证明降速原因。",
             fontsize=10.6, color=GRAY)
    return fig


if __name__ == "__main__":
    with (OUT / "phases.tsv").open(encoding="utf-8-sig", newline="") as f:
        rows = {r["phase"]: r for r in csv.DictReader(f, delimiter="\t") if r["phase"] in PHASES}
    fig = draw(rows)
    fig.savefig(OUT / "mixed.png", dpi=160, facecolor="white")
    plt.close(fig)
