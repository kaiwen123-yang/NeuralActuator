"""Generate Fig. 10 diagnostics from actual synchronized traces, plus Table VII comparison."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

from common import check, Pinned, sha
from torque import TRACES
from figure_trace import FIG_TRACES
from force import TASKS

INK, GREY, GRID = "#152f45", "#576d7c", "#dce6eb"
CURRENT, ROLLOUT, MEASURED = "#087d78", "#bf4d21", "#828fa0"


def style(font):
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({"font.family": font_manager.FontProperties(fname=font).get_name(),
                         "font.size": 10, "axes.unicode_minus": False, "text.color": INK,
                         "axes.labelcolor": GREY, "xtick.color": GREY, "ytick.color": GREY,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False})


def trace(src, mjx, measured, report, reference=False):
    dest = report/"fig10/reference" if reference else report/"fig10"
    hashes = json.loads((dest/"check.json").read_text())["sha256"]
    tasks = FIG_TRACES if reference else TRACES
    titles = ["上半组  /  负 X 方向接触", "下半组  /  负 Y 方向接触"] if reference else ["400 g 举持", "500 g 抓放"]
    group = "force_sensor" if reference else "weight_all"
    heading = ("图 10 的电流匹配试次  /  OMX 四个转轴，六向测力公开模型，固定前 500 步"
               if reference else "载荷补充对照  /  OMX 四个转轴，公开 EMA 检查点，按原时间戳逐行配对")
    fig, axes = plt.subplots(8, 2, figsize=(13, 11), sharex="col", sharey=False)
    fig.subplots_adjust(left=.093, right=.984, top=.84, bottom=.100, hspace=.34, wspace=.113)
    fig.text(.033, .953, "同一时刻的电流与驱动量", size=20, weight="bold")
    fig.text(.033, .919, heading, size=12, color=GREY)
    fig.legend([Line2D([], [], color=c, lw=2) for c in (CURRENT, ROLLOUT, MEASURED)],
               ["实测电流（mA）", "MJX 滚动驱动量", "实测状态前向驱动量"],
               ncol=3, frameon=False, loc="upper right", bbox_to_anchor=(.988, .984))
    for col, (task, title) in enumerate(zip(tasks, titles)):
        data = pd.read_csv(src.path(src.cfg(group)["test_datasets"][task]))
        t = np.arange(500) if reference else data.timestamp.to_numpy()[:-1]
        traces = []
        for directory, key in ((mjx, "new_MJX"), (measured, "R1-D")):
            file = directory / (task+".npz")
            check(sha(file) == hashes[f"{key}/{file.name}"], "inference changed")
            with np.load(file, allow_pickle=False) as payload:
                traces.append(payload["tau"][:len(t)])
        axes[0, col].set_title(f"{title}   /   {len(t):,} 步", loc="left", size=13, weight="bold", pad=17)
        for j in range(4):
            a, b = axes[2*j:2*j+2, col]
            a.plot(t, data[f"current{j+1}"].to_numpy()[:len(t)], lw=1, color=CURRENT)
            b.plot(t, traces[1][:, j], lw=.88, color=MEASURED, alpha=.82)
            b.plot(t, traces[0][:, j], lw=.88, color=ROLLOUT)
            for ax in (a, b):
                ax.set_xlim(0, t[-1])
                ax.tick_params(length=0, labelsize=9)
                ax.set_axisbelow(True)
                ax.grid(axis="x", color=GRID, lw=.65)
                ax.axhline(0, color=GRID, lw=1, zorder=0)
                ax.yaxis.set_major_locator(MaxNLocator(nbins=3, min_n_ticks=2))
            if col == 0:
                for ax, name, color in ((a, "电流", CURRENT), (b, "驱动量", ROLLOUT)):
                    ax.text(-.177, .5, f"J{j+1}\n{name}", transform=ax.transAxes,
                            va="center", ha="left", size=10, color=color, weight="bold")
        axes[-1, col].set_xlabel("时间步（从 0 开始）" if reference else "时间（s）", labelpad=7)
    fig.text(.033, .020, "各图纵轴独立，电流和模型输出均保留原始刻度。驱动量进入仿真器，OMX 没有实测关节力矩。原图的参数快照未确认。", size=10, color=GREY)
    fig.savefig(dest/"current_torque.png", dpi=140)
    plt.close(fig)


def comparison(report):
    cells = pd.read_csv(report/"vii/cells.tsv", sep="\t")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 6.1), sharey=True)
    fig.subplots_adjust(left=.135, right=.912, top=.755, bottom=.18, wspace=.38)
    fig.text(.027, .91, "首 100 步的三分量外力 MAE", size=19, weight="bold")
    fig.text(.027, .848, "表 VII  /  单位 N。四条抓放轨迹的前 100 步都没有非零载荷标签。", size=11, color=GREY)
    fig.legend([Line2D([], [], marker="o", markersize=8, ls="", markerfacecolor=c, markeredgecolor=e)
                for c,e in (("white",GREY),(CURRENT,CURRENT))], ["论文 v2", "本次核验"],
               ncol=2, frameon=False, loc="upper right", bbox_to_anchor=(.981, .964))
    for ax, method, title, limit in zip(axes, ["ID-Linear", "NeuralActuator"],
          ["ID-Linear   /   公式重建", "NeuralActuator   /   公开权重 R1-W"], [2.50, .26]):
        part = cells[cells.method == method].set_index("task").loc[TASKS+["mean"]]
        ax.set_title(title, loc="left", fontsize=13, weight="bold", pad=15)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, lw=.65)
        ax.axhspan(6.55, 7.45, color="#ecf5f4", lw=0)
        ax.axhline(2.5, color=GRID, lw=.8)
        ax.set_xlim(-.022*limit, limit)
        ax.set_ylim(7.6, -.6)
        ax.tick_params(length=0, pad=7)
        ax.set_yticks(np.arange(8), ["举持   200 g", "举持   300 g", "举持   400 g",
                                    "抓放   200 g", "抓放   300 g", "抓放   400 g", "抓放   500 g", "七项等权均值"])
        for index, (paper, result) in enumerate(zip(part.paper_N, part.result_N)):
            ax.plot([paper, result], [index, index], lw=1.5, color="#bbcbd4")
            ax.plot(paper, index, "o", ms=7, mew=1.3, mec=GREY, mfc="white")
            ax.plot(result, index, "o", ms=6, color=CURRENT)
            label = "<0.001" if result < .001 else f"{result:.3f}"
            ax.text(1.175, index, label, transform=ax.get_yaxis_transform(), ha="right",
                    color=CURRENT, va="center", fontsize=10)
        ax.text(1.175, 1.04, "核验值", transform=ax.transAxes, ha="right", color=CURRENT, fontsize=10)
    fig.text(.027, .044, "左右两图量程不同。数字标注为本次核验值。ID-Linear 的标定和差分细节未公开，另两种传统基线暂缺原参数。", color=GREY, size=10)
    fig.savefig(report/"vii/forces.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    arg = argparse.ArgumentParser()
    for key in ("source", "mjx", "measured", "report", "font"):
        arg.add_argument(key, type=Path)
    arg.add_argument("--reference", type=Path, help="sensor MJX directory for paper Fig. 10")
    args = arg.parse_args()
    style(args.font)
    trace(Pinned(args.source), args.mjx, args.measured, args.report)
    comparison(args.report)
    if args.reference:
        trace(Pinned(args.source), args.reference, args.measured, args.report, reference=True)
