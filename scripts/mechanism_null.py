#!/usr/bin/env python
"""信号住在哪 —— 在【真零假设】下重算,而不是对着那个坏掉的 floor。

`leak_locus.py` 的消融本身(毁掉水平/时序/细节后重跑攻击)是有效的,坏的是它拿来
比较的那个参照:`_floor` 沿时间轴打乱,逐值保留了窗口的数值分布,而 CGM 的身份
几乎全住在那里。所以「毁掉 X 之后降到地板」这句话没有依据。

这里换成 membership_null.py 那个零假设:对目标 t,每个 include_j(j≠t)都是合法
非成员,于是每个变换下都有 25 个真零假设抽样,可以问「这个变换之后还剩几个
受试者显著」。只跑泄漏最重的那个 arm —— 机制是关于【它的信号住在哪】。

逐人输出(2026-09-28 加)
------------------------
Fig. 4 要回答「排序之后仍被检出的是谁、他们原本是什么表型」,旧版只存了计数。
计算逻辑一行没动,只是把每个目标的 gap / z / p 存下来,并按 cell 分片落盘。
`--merge` 会逐项对照冻结的旧汇总 `mechanism_null.summary_v1.json`
(n_sig / sig_outlier / sig_control 逐位,median_gap 到 1e-6 相对),对不上就报
MISMATCH 并以非零退出 —— 否则就是改坏了。

读逐人结果时:这里只有 DiM-TS(matrix_{cell})。「检出」= 目标自己的模型在 26 个里
排第 1(p=1/26);零假设下每个 (cell, 变换) 期望约 1 人被误标,21 张逐人图合计约
21 个。所以单个具名患者「排序后仍被检出」不是证据,跨 cell 一致才是 —— 画图用
连续的 z / 排名,并在旁边标零假设期望。

    qsub -v CELL=d1_c1 scripts/pbs/dev/mechanism_null.pbs      # 每个 cell 一个作业
    python scripts/mechanism_null.py --merge
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np

from cgmoutlier._env import check as _envcheck                       # noqa: E402
_envcheck()
from cgmoutlier.data.cohort import load as load_cohort               # noqa: E402
from cgmoutlier.attack.statistic import window_distances, _match     # noqa: E402

_diff   = lambda X: np.diff(X, axis=1)
_sorted = lambda X: np.sort(X, axis=1)
_hourly = lambda X: X[:, :X.shape[1] // 12 * 12].reshape(
              len(X), X.shape[1] // 12, 12, X.shape[2]).mean(2)
_level  = lambda X: X - X.mean(1, keepdims=True)
_zscore = lambda X: (X - X.mean(1, keepdims=True)) / (X.std(1, keepdims=True) + 1e-6)

TRANSFORMS = {
    "untouched":      lambda X: X,
    "hourly":         _hourly,                       # 一小时内的细节
    "level":          _level,                        # 只去绝对水平
    "zscore":         _zscore,                       # 水平 + 幅度
    "diff":           _diff,                         # 水平 + 低频
    "sorted":         _sorted,                       # 时序
    "diff+sorted":    lambda X: _sorted(_diff(X)),   # 两者
}
ARMS = {"d1_c1": "results/runs/matrix_d1_c1",
        "d1_c2": "results/runs/matrix_d1_c2",
        "d7_c1": "results/runs/matrix_d7_c1"}
DESIGN = Path("results/matrix/design/rep1"); SEED = 2026
OUTDIR = Path("results/matrix/mechanism_null")
REFERENCE = Path("results/matrix/mechanism_null.summary_v1.json")
SUMMARY_KEYS = ("n_sig", "sig_outlier", "sig_control", "median_gap")


def run(cell: str) -> dict:
    design = json.loads((DESIGN / "design.json").read_text())
    pairs = design["pairs"]
    tree = Path(ARMS[cell])
    X, sids, _ = load_cohort(f"data/cohort/matrix_{cell}")
    sids = np.asarray([str(s) for s in sids])
    names = ["base"] + [p["member"] for p in pairs]
    missing = [n for n in names if not (tree / n / "samples.npy").exists()]
    if missing:
        raise SystemExit(f"[mech] {cell}: 缺 {len(missing)} 个模型 (如 {missing[:3]}),不跑半张表")
    S = {n: np.load(tree / n / "samples.npy", mmap_mode="r") for n in names}
    kmin = min(len(v) for v in S.values())
    cell_out = {}
    for tname, fn in TRANSFORMS.items():
        nsig = 0; sig_o = 0; sig_c = 0; gaps = []; rows = []
        for p in pairs:
            t, grp, mem = str(p["target"]), p["group"], p["member"]
            R = fn(np.ascontiguousarray(np.asarray(X)[sids == t], np.float32))
            dm = {}
            for n in names:
                Sn, _, _ = _match(np.asarray(S[n], np.float32),
                                  np.empty((kmin,) + S[n].shape[1:], np.float32),
                                  t, SEED, True)
                dm[n] = float(window_distances(R, fn(Sn), set_reduce="min").mean())
            others = [q["member"] for q in pairs if q["member"] != mem]
            ref = float(np.mean([dm[o] for o in others]))
            obs = ref - dm[mem]                       # 不依赖 base
            null = np.array([ref - dm[o] for o in others])
            p_emp = float((null >= obs).sum() + 1) / (len(null) + 1)
            z = float((obs - null.mean()) / (null.std(ddof=1) + 1e-12))
            gaps.append(obs)
            rows.append(dict(target=t, group=grp, n_windows=int(len(R)),
                             d_member=dm[mem], loo_ref=ref, loo_gap=obs,
                             null_mean=float(null.mean()), null_sd=float(null.std(ddof=1)),
                             z=z, p_emp=p_emp, detected=bool(p_emp < 0.05)))
            if p_emp < 0.05:
                nsig += 1; sig_o += grp == "outlier"; sig_c += grp == "control"
        cell_out[tname] = dict(n_sig=nsig, sig_outlier=int(sig_o),
                               sig_control=int(sig_c),
                               median_gap=float(np.median(gaps)), rows=rows)
        print(f"[mech] {cell:6s} {tname:12s} 显著 {nsig:2d}/26 "
              f"(离群 {sig_o}/13 对照 {sig_c}/13)  gap 中位 {np.median(gaps):+.5f}",
              flush=True)
    return dict(cell=cell, arm=str(tree), kmin=int(kmin), seed=SEED, transforms=cell_out)


def merge() -> int:
    parts = {p.stem: json.loads(p.read_text()) for p in sorted(OUTDIR.glob("*.json"))}
    missing = [c for c in ARMS if c not in parts]
    if missing:
        raise SystemExit(f"[mech] 缺分片 {missing},不合并半张表")
    # 三个计数必须逐位相等;median_gap 是 float32 sgemm 的差,不同节点/线程数的 BLAS
    # 末位会抖(相对 ~1e-6),所以只要求 1e-6 相对,并把实测最大偏差打出来。
    ref = json.loads(REFERENCE.read_text())
    out, bad, worst = {}, [], 0.0
    for cell in ARMS:
        out[cell] = parts[cell]["transforms"]
        for tname, v in out[cell].items():
            for k in SUMMARY_KEYS:
                old, new = ref[cell][tname][k], v[k]
                if k == "median_gap":
                    rel = abs(old - new) / max(1e-12, abs(old))
                    worst = max(worst, rel)
                    # 绝对下限:diff+sorted 的中位数本身 ~1e-6,纯相对容差会被末位噪声打穿
                    same = abs(old - new) <= 1e-6 * abs(old) + 1e-8
                else:
                    same = old == new
                if not same:
                    bad.append(f"{cell}/{tname}/{k}: 旧 {old} 新 {new}")
    for b in bad:
        print(f"[mech] MISMATCH {b}", flush=True)
    if bad:
        raise SystemExit(f"[mech] {len(bad)} 处与冻结汇总不一致,不写出 —— 先查清楚")
    dest = Path("results/matrix/mechanism_null.json")
    dest.write_text(json.dumps(out, indent=1))
    print(f"[mech] 自检通过:3 cell x {len(TRANSFORMS)} 变换的计数逐位复现 {REFERENCE.name},"
          f"median_gap 最大相对偏差 {worst:.1e}")
    print(f"[mech] 写出 {dest}(旧键不变,每个变换多一个 rows 列表)")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=sorted(ARMS))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge()
    if not a.cell:
        raise SystemExit("要么 --cell X,要么 --merge")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    res = run(a.cell)
    dest = OUTDIR / f"{a.cell}.json"
    dest.write_text(json.dumps(res, indent=1))
    print(f"[mech] 写出 {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
