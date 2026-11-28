#!/usr/bin/env python
"""DiM-TS 的 utility 与成员暴露随训练步数的变化(补充图),只读盘上已有的结果。

数据从哪来
----------
`results/runs/sweep_<cell>_ms<k>/` 是从论文 DiM-TS 那次训练(`results/runs/matrix_<cell>`)
的第 k 个 checkpoint(k x 10,000 步)重新采样得到的发布:base 和 26 个 include 用的都是
同一个 checkpoint,500 步去噪。所以 ms10 就是论文 Table 1 的那组权重,只是另抽了一次样本。

* utility = Context-FID(`sweep/quality_tsgem/<cell>_ms<k>.json` 的 base)。每个 checkpoint
  单独一个作业打分,跨作业重打分差 1-5%(docs/PITFALLS.md),而 ms10 的 FID 和 Table 1
  对不上(0.083 vs 0.095 等),原因是样本不同。图注要说。
* 隐私 = 每个病人的 window AUC(`sweep/subject_auc/<cell>_ms<k>/per_subject.csv`):
  P(d_out[i] > d_in[j]),对该病人所有窗口对 (i,j) 的 Mann-Whitney(不是逐窗口配对);d_in 是到 include_t 发布的最近邻距离,d_out 是到同一 checkpoint 的
  base 发布。0.5 = 没有信号。**这不是正文 Table 1 / ROC 的 26 个发布排名统计量**,
  sweep 只存了 member 对 base 的距离,排名统计量在这里算不出来。

只画 DiM-TS。CGM-FM 在中间步数没有 include 模型(只训练过最终预算),所以没有隐私曲线;
用户 2026-11-27 决定:要比就两条曲线都画,否则不放 CGM-FM。

    /data/projects/11704243/lcheng/envs/dimts/bin/python scripts/dimts_steps_tradeoff.py \
        [audit_dir] [audit_out]      # 在仓库根目录运行
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

SWEEP = Path("results/matrix/sweep")
FIG = Path("Paper_5_MIA/figs/publication/figS_dimts_steps")
SOURCE = Path("Paper_5_MIA/figs/source_data/figS_dimts_steps.csv")
CELLS = ("d1_c1", "d1_c2", "d7_c1")
TITLES = {"d1_c1": "1 day, glucose", "d1_c2": "1 day, glucose + basal",
          "d7_c1": "7 days, glucose"}
MILESTONES = (2, 3, 4, 6, 8, 10)          # 两项都有的 checkpoint;ms1/ms5 只有 base 的 FID
STEP = 10_000
RED = "#B8433A"                            # DiM-TS,和 roc_rank.py / common.js 一致


def read_cell(cell):
    rows = []
    for k in MILESTONES:
        q = json.loads((SWEEP / "quality_tsgem" / f"{cell}_ms{k}.json").read_text())
        base = [v for key, v in q.items() if key.rstrip("/").endswith("/base")]
        if len(base) != 1:
            raise SystemExit(f"{cell} ms{k}: 找到 {len(base)} 个 base 的 FID")
        with open(SWEEP / "subject_auc" / f"{cell}_ms{k}" / "per_subject.csv") as f:
            auc = np.array([float(r["auc"]) for r in csv.DictReader(f)])
        with open(SWEEP / "subject_auc" / f"{cell}_ms{k}" / "per_replicate.csv") as f:
            lo = np.array([float(r["auc_lo"]) for r in csv.DictReader(f)])
        if len(auc) != 26:
            raise SystemExit(f"{cell} ms{k}: {len(auc)} 个病人,应为 26")
        q1, med, q3 = np.percentile(auc, [25, 50, 75])
        rows.append(dict(setting=cell, steps=k * STEP, context_fid=base[0]["context_fid"],
                         auc_median=med, auc_q1=q1, auc_q3=q3,
                         n_auc_above_0_5=int((auc > 0.5).sum()),
                         n_ci_above_0_5=int((lo > 0.5).sum()), n_targets=len(auc)))
    return rows


def plot(data, audit_dir=None, audit_out="figS_dimts_steps"):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    import glob
    from matplotlib import font_manager
    # 没有 Arial 的机器(集群)用度量相同的 Liberation Sans,和 D3 图的 Firefox 渲染一致
    for f in glob.glob("/usr/share/fonts/liberation-sans/LiberationSans-*.ttf"):
        font_manager.fontManager.addfont(f)
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans", "sans-serif"],
        "svg.fonttype": "none", "pdf.fonttype": 42, "font.size": 7,
        "text.color": "#222222", "axes.labelcolor": "#222222",
        "axes.spines.right": False, "axes.spines.top": False,
        "axes.linewidth": 0.8, "legend.frameon": False,
    })
    # 步数用同一色相的深浅编码:浅 = 早,深 = 晚(论文用的 100k 最深)
    shade = LinearSegmentedColormap.from_list("dimts", ["#F0C4BE", RED, "#4A1410"])
    cols = {k: shade(i / (len(MILESTONES) - 1)) for i, k in enumerate(MILESTONES)}

    # 按论文正文宽度 130.75 mm 画(LaTeX 不再缩放),字号就是印出来的字号
    fig, axes = plt.subplots(1, 3, figsize=(130.75 / 25.4, 62 / 25.4), sharey=True)
    fig.subplots_adjust(left=0.10, right=0.985, top=0.87, bottom=0.36, wspace=0.16)
    for ax, cell, label in zip(axes, CELLS, "abc"):
        rows = data[cell]
        x = np.array([r["context_fid"] for r in rows])
        y = np.array([r["auc_median"] for r in rows])
        ax.axhline(0.5, color="#C9D0D4", lw=0.7, zorder=1)
        ax.plot(x, y, color="#9AA4AA", lw=0.7, zorder=2)          # 按训练顺序连线
        for r, k in zip(rows, MILESTONES):
            ax.vlines(r["context_fid"], r["auc_q1"], r["auc_q3"], color=cols[k], lw=1.0,
                      zorder=3)
            end = k == MILESTONES[-1]
            ax.plot(r["context_fid"], r["auc_median"], "o", ms=4.2 if end else 3.6,
                    mfc=cols[k], mec="#222222" if end else "white", mew=0.7 if end else 0.4,
                    zorder=4)
        pad = 0.08 * (x.max() - x.min())
        ax.set_xlim(x.min() - pad, x.max() + pad)
        ax.set(ylim=(0.45, 0.80), yticks=[0.5, 0.6, 0.7, 0.8])
        ax.set_xlabel("Context-FID", labelpad=2)
        ax.tick_params(labelsize=7, length=2.5, pad=2)
        ax.xaxis.set_major_locator(mpl.ticker.MaxNLocator(3))
        ax.set_title(TITLES[cell], fontsize=7, loc="center", pad=4)
        ax.text(-0.02, 1.06, label, transform=ax.transAxes, fontsize=8,
                fontweight="bold", ha="right", va="bottom")
    axes[0].set_ylabel("Per-participant membership AUC")
    handles = [Line2D([], [], ls="", marker="o", ms=3.6, mfc=cols[k],
                      mec="#222222" if k == MILESTONES[-1] else "white",
                      mew=0.7 if k == MILESTONES[-1] else 0.4,
                      label=f"{k * STEP // 1000}k" + (" (Table 1)" if k == MILESTONES[-1] else ""))
               for k in MILESTONES]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), fontsize=7,
               title="DiM-TS training steps", title_fontsize=7, handletextpad=0.2,
               columnspacing=0.9, bbox_to_anchor=(0.54, 0.0))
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


def main():
    data = {c: read_cell(c) for c in CELLS}
    with open(SOURCE, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(data[CELLS[0]][0]))
        w.writeheader()
        for c in CELLS:
            w.writerows(data[c])
    for c in CELLS:
        for r in data[c]:
            print(f"{c} {r['steps']:>7,d}  FID {r['context_fid']:.3f}  AUC median "
                  f"{r['auc_median']:.3f} [{r['auc_q1']:.3f}, {r['auc_q3']:.3f}]  "
                  f">0.5 {r['n_auc_above_0_5']:2d}/26  CI>0.5 {r['n_ci_above_0_5']:2d}/26")
    print(f"写出 {SOURCE}")
    plot(data, *sys.argv[1:3])


if __name__ == "__main__":
    main()
