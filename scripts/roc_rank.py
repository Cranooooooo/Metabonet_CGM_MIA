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
    "backbone":    ("IG-FM backbone", "#167D9A", (0, (2, 1.5)), 0.9, 4),
    "fourierdiff": ("FourierDiffusion", "#9AA4AA", "-", 0.7, 2),
    "diffwave":    ("DiffWave", "#9AA4AA", (0, (3, 1.5)), 0.7, 2),
    "diffusionts": ("Diffusion-TS", "#9AA4AA", (0, (1, 1)), 0.7, 2),
    "copy_paste":  ("Copy-paste", "#222222", (0, (4, 2)), 1.0, 3),
}


def curve(r: np.ndarray):
    """(FPR, TPR),从 m=0 到 m=26 共 27 个点。"""
    m = np.arange(N + 1)
    hit = np.array([(r <= k).sum() for k in m])
    return (m * len(r) - hit) / (len(r) * (N - 1)), hit / len(r)


def auc_of(r):
    return float(np.mean((N - r) / (N - 1)))


def summarise(r, rng, n_boot=10000):
    boot = np.array([auc_of(rng.choice(r, len(r))) for _ in range(n_boot)])
    lo, hi = np.percentile(boot, [2.5, 97.5])
    # 零假设下成员在 26 个候选里的名次均匀;假设目标独立,所以这个 p 只是描述
    sim = np.array([auc_of(rng.randint(1, N + 1, len(r))) for _ in range(n_boot)])
    a = auc_of(r)
    p = float(((sim >= a).sum() + 1) / (n_boot + 1))
    fpr, tpr = curve(r)
    return dict(auc=a, auc_lo=float(lo), auc_hi=float(hi), p_uniform_ranks=p,
                n_rank1=int((r == 1).sum()), tpr_at_rank1=float(tpr[1]),
                fpr_at_rank1=float(fpr[1]), median_rank=float(np.median(r)),
                fpr=[float(x) for x in fpr], tpr=[float(x) for x in tpr])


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
            for m, (x, y) in enumerate(zip(s["fpr"], s["tpr"])):
                w.writerow([cell, STYLE[arm][0], m, x, y])
    with open(SOURCE / "fig_roc_summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["setting", "generator", "auc", "auc_lo", "auc_hi", "p_uniform_ranks",
                    "detected", "tpr_rank1", "fpr_rank1"])
        for key, s in out["cells"].items():
            cell, arm = key.split("/")
            w.writerow([cell, STYLE[arm][0], s["auc"], s["auc_lo"], s["auc_hi"],
                        s["p_uniform_ranks"], s["n_rank1"], s["tpr_at_rank1"],
                        s["fpr_at_rank1"]])
    print(f"写出 {SOURCE}/fig_roc_curves.csv, fig_roc_summary.csv")


def plot(out, audit_dir=None, audit_out="fig_roc"):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
        "text.color": "#222222", "axes.labelcolor": "#222222",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.8, "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 3, figsize=(176 / 25.4, 72 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.065, right=0.975, top=0.90, bottom=0.17, wspace=0.14)
    for ax, cell, label in zip(axes, CELLS, "abc"):
        ax.plot([0, 1], [0, 1], color="#C9D0D4", lw=0.7, zorder=1)
        lines = []
        for arm, (name, col, ls, lw, z) in STYLE.items():
            s = out["cells"].get(f"{cell}/{arm}")
            if s is None:
                continue
            ln, = ax.step(s["fpr"], s["tpr"], where="post", color=col, ls=ls, lw=lw,
                          zorder=z, label=f"{name}, {s['auc']:.2f}")
            lines.append(ln)
            if arm in ("dimts", "ours", "copy_paste"):      # 论文 Table 的检出阈值
                ax.plot(s["fpr_at_rank1"], s["tpr_at_rank1"], "o", ms=3.2, mfc=col,
                        mec="white", mew=0.4, zorder=z + 2, clip_on=False)
        ax.set(xlim=(0, 1), ylim=(0, 1), xticks=[0, .5, 1], yticks=[0, .5, 1],
               xticklabels=["0", "0.5", "1"], yticklabels=["0", "0.5", "1"],
               xlabel="False positive rate")
        ax.set_aspect("equal")
        ax.set_title(TITLES[cell], fontsize=7, loc="center", pad=4)
        ax.text(-0.02, 1.075, label, transform=ax.transAxes, fontsize=8,
                fontweight="bold", ha="right", va="bottom")
        ax.legend(handles=lines, loc="lower right", fontsize=5.5, title="Generator, AUC",
                  title_fontsize=5.5, handlelength=1.8, labelspacing=0.25,
                  borderaxespad=0.1, alignment="right")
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
