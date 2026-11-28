#!/usr/bin/env python
"""成员推断的 ROC 曲线,直接从盘上的排名算,不需要样本、不需要训练。

为什么是排名而不是分数
----------------------
论文的 `Exposed` 是 p_emp < 0.05,而 p_emp 的分辨率是 1/26,所以它实际上是一个阈值:
「成员模型在这个病人的 26 个候选发布里排第 1」。把阈值从 rank <= 1 扫到 rank <= 26,
就得到一条完整的曲线。对每个目标 t,它自己的 include 是正样本,其余 25 个 include
都没见过 t,是负样本(design.json 的 symmetric 设计),合计 26 正、650 负:

    TPR(m) = #{t: rank_t <= m} / 26
    FPR(m) = sum_t (m - [rank_t <= m]) / (26 * 25)
    AUC    = mean_t (26 - rank_t) / 25

这三条读法不要超出它们能撑住的范围
----------------------------------
* 阈值是【逐病人】的:攻击者要同时拿到 26 个发布来比较,这是偏强的攻击者,不是只看
  一个发布的现实攻击者。
* 每个病人恰好标记 m 个候选,所以 FPR 不是自由量:m=1 时 FPR = (1-TPR)/25。
  TPR@0.1%FPR 这类指标读不出来,不要报。
* 26 个目标共用同一批发布,而且只有一个重复。对目标做 bootstrap 给出的区间、以及
  假设目标独立的 p 值都偏乐观,是描述而不是检验。

全局阈值的 ROC 需要 26x26 的距离矩阵。membership_null.py 和 attacks_alt.py 都只存了
汇总,而 results/runs 下的 samples.npy 已经不在了,所以这里做不了。不要用 z 列加高斯
假设去伪造负样本。

    /data/projects/11704243/lcheng/envs/dimts/bin/python scripts/roc_rank.py   # 在仓库根目录运行
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

SRC = Path("results/matrix/attacks_alt.json")
NULL = Path("results/matrix/membership_null.json")
OUT = Path("results/matrix/roc_rank.json")
FIG = Path("Paper_5_MIA/figs/publication/fig_roc")
SOURCE = Path("Paper_5_MIA/figs/source_data")
PRIMARY = "min_mean"                   # 冻结的口径,和 membership_null.py 同一个统计量
N = 26
SEED = 2026
CELLS = ("d1_c1", "d1_c2", "d7_c1")
TITLES = {"d1_c1": "1 day, glucose", "d1_c2": "1 day, glucose + basal",
          "d7_c1": "7 days, glucose"}
# 名字、颜色、线型、线宽、图层。颜色取自 Paper_5_MIA/figs/d3/common.js 的 C。
# 这里没有 Chrome,render_d3_figure.sh 跑不了,所以这张图用 matplotlib 画,只共用配色
STYLE = {
    "ours":        ("CGM-FM", "#167D9A", "-", 1.5, 6),
    "dimts":       ("DiM-TS", "#B8433A", "-", 1.5, 5),
    "backbone":    ("Ablated CGM-FM", "#167D9A", (0, (2, 1.5)), 0.9, 4),
    "fourierdiff": ("FourierDiffusion", "#9AA4AA", "-", 0.7, 2),
    "diffwave":    ("DiffWave", "#9AA4AA", (0, (3, 1.5)), 0.7, 2),
    "diffusionts": ("Diffusion-TS", "#9AA4AA", (0, (1, 1)), 0.7, 2),
    "copy_paste":  ("Copy-paste", "#222222", (0, (4, 2)), 1.0, 3),
}
# 仍然参与分析(写进 roc_rank.json,且不改变 bootstrap 的随机数顺序),但不进论文的图和源数据
PAPER_EXCLUDE = {"backbone"}
# 画不确定性带的两条曲线;其余曲线的带照样算、照样写进源数据,只是不画,免得图太乱
BAND_ARMS = ("dimts", "ours")
# 带在固定的 FPR 网格上取分位数。每次 bootstrap 里 FPR(m) 和 TPR(m) 一起动
# (m=1 时 FPR=(1-TPR)/25),所以不能按阈值 m 对齐,只能按 FPR 对齐(vertical averaging)
BAND_GRID = np.linspace(0, 1, 401)


def curve(r: np.ndarray):
    """(FPR, TPR),从 m=0 到 m=26 共 27 个点。"""
    m = np.arange(N + 1)
    hit = np.array([(r <= k).sum() for k in m])
    return (m * len(r) - hit) / (len(r) * (N - 1)), hit / len(r)


def tpr_on_grid(r, grid=BAND_GRID):
    """和作图一致的 step(where="post") 读法:FPR 为 x 时取 FPR(m) <= x 的最大 m 的 TPR。"""
    fpr, tpr = curve(r)
    return tpr[np.searchsorted(fpr, grid, side="right") - 1]


def auc_of(r):
    return float(np.mean((N - r) / (N - 1)))


def summarise(r, rng, n_boot=10000):
    # 带和 AUC 区间用同一批重抽样;只多算曲线,不多消耗随机数,所以 AUC 区间和 p 不变
    samples = [rng.choice(r, len(r)) for _ in range(n_boot)]
    boot = np.array([auc_of(x) for x in samples])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    band_lo, band_hi = np.percentile(np.array([tpr_on_grid(x) for x in samples]),
                                     [2.5, 97.5], axis=0)
    # 零假设下成员在 26 个候选里的名次均匀;假设目标独立,所以这个 p 只是描述
    sim = np.array([auc_of(rng.randint(1, N + 1, len(r))) for _ in range(n_boot)])
    a = auc_of(r)
    p = float(((sim >= a).sum() + 1) / (n_boot + 1))
    fpr, tpr = curve(r)
    return dict(auc=a, auc_lo=float(lo), auc_hi=float(hi), p_uniform_ranks=p,
                n_rank1=int((r == 1).sum()), tpr_at_rank1=float(tpr[1]),
                fpr_at_rank1=float(fpr[1]), median_rank=float(np.median(r)),
                fpr=[float(x) for x in fpr], tpr=[float(x) for x in tpr],
                band=dict(fpr=[float(x) for x in BAND_GRID],
                          tpr_lo=[float(x) for x in band_lo],
                          tpr_hi=[float(x) for x in band_hi]))


def analyse():
    src = json.loads(SRC.read_text())
    null = json.loads(NULL.read_text())
    rng = np.random.RandomState(SEED)
    out = {"definition": __doc__.split("这三条读法")[0].strip(), "source": str(SRC),
           "primary_attack": PRIMARY, "n_targets": N, "n_negatives": N * (N - 1),
           "cells": {}}
    for key in sorted(src):
        rows = src[key]["rows"]
        r = np.array([x["attacks"][PRIMARY]["rank"] for x in rows])
        # 和论文表格是同一批数,对不上就是这里错了
        n_table = sum(x["p_emp"] < 0.05 for x in null[key])
        if int((r == 1).sum()) != n_table:
            raise SystemExit(f"{key}: rank-1 {int((r == 1).sum())} != 表格 {n_table}")
        s = summarise(r, rng)
        g = np.array([x["group"] for x in rows])
        s["by_group"] = {name: dict(auc=auc_of(r[g == name]),
                                    n_rank1=int((r[g == name] == 1).sum()))
                         for name in ("outlier", "control")}
        s["auc_by_attack"] = {a: auc_of(np.array([x["attacks"][a]["rank"] for x in rows]))
                              for a in rows[0]["attacks"]}
        s["ranks"] = {x["target"]: int(x["attacks"][PRIMARY]["rank"]) for x in rows}
        out["cells"][key] = s
        print(f"{key:20s} AUC {s['auc']:.3f} [{s['auc_lo']:.3f}, {s['auc_hi']:.3f}] "
              f"rank-1 {s['n_rank1']:2d}/26 FPR {s['fpr_at_rank1']:.4f} "
              f"p={s['p_uniform_ranks']:.4f} "
              f"out/ctl {s['by_group']['outlier']['auc']:.3f}/"
              f"{s['by_group']['control']['auc']:.3f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(f"写出 {OUT}")
    write_source(out)
    return out


def write_source(out):
    """配图的源数据,和 figs/source_data 里其余的表同一个位置。"""
    with open(SOURCE / "fig_roc_curves.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "generator", "rank_threshold", "fpr", "tpr"])
        for key, s in out["cells"].items():
            cell, arm = key.split("/")
            if arm in PAPER_EXCLUDE:
                continue
            for m, (x, y) in enumerate(zip(s["fpr"], s["tpr"])):
                w.writerow([cell, STYLE[arm][0], m, x, y])
    with open(SOURCE / "fig_roc_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "generator", "auc", "auc_lo", "auc_hi", "p_uniform_ranks",
                    "detected", "tpr_rank1", "fpr_rank1"])
        for key, s in out["cells"].items():
            cell, arm = key.split("/")
            if arm in PAPER_EXCLUDE:
                continue
            w.writerow([cell, STYLE[arm][0], s["auc"], s["auc_lo"], s["auc_hi"],
                        s["p_uniform_ranks"], s["n_rank1"], s["tpr_at_rank1"],
                        s["fpr_at_rank1"]])
    with open(SOURCE / "fig_roc_bands.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "generator", "fpr", "tpr_lo", "tpr_hi"])
        for key, s in out["cells"].items():
            cell, arm = key.split("/")
            if arm in PAPER_EXCLUDE:
                continue
            b = s["band"]
            for x, lo, hi in zip(b["fpr"], b["tpr_lo"], b["tpr_hi"]):
                w.writerow([cell, STYLE[arm][0], x, lo, hi])
    print(f"写出 {SOURCE}/fig_roc_curves.csv, fig_roc_summary.csv, fig_roc_bands.csv")


def plot(out, audit_dir=None, audit_out="fig_roc"):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import glob
    from matplotlib import font_manager
    # 没有 Arial 的机器(集群)用度量相同的 Liberation Sans,和 D3 图的 Firefox 渲染一致
    for f in glob.glob("/usr/share/fonts/liberation-sans/LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(f)
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
        "text.color": "#222222", "axes.labelcolor": "#222222",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.8, "legend.frameon": False,
    })
    # 按论文正文宽度 130.75 mm 画(LaTeX 不再缩放),所以字号就是印出来的字号:正文 7 pt、面板字母 8 pt。
    # 面板太窄,图例放不进去:生成器名放到底部共用图例,每个面板右下角只列 AUC(颜色对应曲线)。
    fig, axes = plt.subplots(1, 3, figsize=(130.75 / 25.4, 66 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.085, right=0.985, top=0.90, bottom=0.30, wspace=0.12)
    handles = {}
    for ax, cell, label in zip(axes, CELLS, "abc"):
        ax.plot([0, 1], [0, 1], color="#C9D0D4", lw=0.7, zorder=1)
        for arm, (name, col, ls, lw, z) in STYLE.items():
            if arm in PAPER_EXCLUDE:
                continue
            s = out["cells"].get(f"{cell}/{arm}")
            if s is None:
                continue
            if arm in BAND_ARMS:
                b = s["band"]
                ax.fill_between(b["fpr"], b["tpr_lo"], b["tpr_hi"], step="post",
                                color=col, alpha=0.16, lw=0, zorder=z - 3)
            ln, = ax.step(s["fpr"], s["tpr"], where="post", color=col, ls=ls, lw=lw,
                          zorder=z, label=name)
            handles.setdefault(arm, ln)
            if arm in ("dimts", "ours", "copy_paste"):      # 论文 Table 的检出阈值
                ax.plot(s["fpr_at_rank1"], s["tpr_at_rank1"], "o", ms=3.2, mfc=col,
                        mec="white", mew=0.4, zorder=z + 2, clip_on=False)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1],
               xticklabels=["0", "0.5", "1"], yticklabels=["0", "0.5", "1"])
        ax.set_xlabel("False positive rate", labelpad=2)
        ax.tick_params(labelsize=7, length=2.5, pad=2)
        ax.set_aspect("equal")
        ax.set_title(TITLES[cell], fontsize=7, loc="center", pad=4)
        ax.text(-0.02, 1.075, label, transform=ax.transAxes, fontsize=8,
                fontweight="bold", ha="right", va="bottom")
        # 只标 CGM-FM 和 DiM-TS 的 AUC(右下角空白处);全部 AUC 见 Table 1
        for i, arm in enumerate(("ours", "dimts")):
            s_ = out["cells"].get(f"{cell}/{arm}")
            ax.text(0.98, 0.04 + 0.11 * (1 - i), f"{STYLE[arm][0]}  {s_['auc']:.2f}", transform=ax.transAxes,
                    fontsize=7, ha="right", va="bottom", color=STYLE[arm][1])
    order = [a for a in STYLE if a in handles]
    fig.legend([handles[a] for a in order], [STYLE[a][0] for a in order], loc="lower center",
               ncol=3, fontsize=7, handlelength=2.2, columnspacing=1.6, labelspacing=0.3,
               bbox_to_anchor=(0.535, 0.0), frameon=False)
    axes[0].set_ylabel("True positive rate")
    fig.canvas.draw()
    if audit_dir:
        sys.path.insert(0, audit_dir)
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, json_out=f"{audit_out}.alignment.json", overlay_svg=f"{audit_out}.alignment.svg",
            tolerance_pt=1.5, gutter_tolerance_pt=1.5, strict=True)
    fig.savefig(f"{FIG}.pdf")
    fig.savefig(f"{FIG}.png", dpi=600)
    print(f"写出 {FIG}.pdf/.png")


if __name__ == "__main__":
    plot(analyse(), *sys.argv[1:3])
