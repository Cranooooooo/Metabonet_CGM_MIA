#!/usr/bin/env python
"""不止一种攻击 —— 「我们的模型只泄漏 1/26」目前只在【一种】统计量下成立。

这是一个阴性结论,而阴性结论对攻击的选择极其敏感。隐私论文的审稿人一定会问:换一个
更强的攻击还成立吗?现在答不了,因为全篇只跑了 set_reduce="min" + subject_reduce="mean"
这一个变体(`attack/statistic.py` 里那个在 copy_paste 上冻结下来的口径)。

这个脚本不训练任何东西,复用盘上现成的 27 个发布,在【同一个真零假设】下跑一组攻击,
并且给出一个【对「试了多个攻击」做过校正的】p 值。

六个攻击,全部约定「越小越像成员」
----------------------------------
  min_mean   每个真实窗口到发布集的最近邻距离,再对窗口取均值    (已发表口径,做对照)
  min_min    只看最暴露的那一个窗口                              (单窗口最坏情况)
  min_q10    最近邻距离的 10 分位                                (最暴露的那一小撮)
  mean_mean  到整个发布【分布】的平均距离,而不是最近邻          (换掉记忆化读数)
  nnratio    最近邻 / 次近邻 的比值,再对窗口取均值              (DCR 型:近得反常?)
  winrank    逐窗口把 26 个发布排序,取成员发布的平均归一化名次  (按【窗口】聚合而非按人)

`nnratio` 是标准 distance-to-closest-record 系的做法:它对「这个发布整体离得近」
不敏感,只对「这一条近得不像同分布的其他样本」敏感,所以它能抓到 min_mean 抓不到的
那种局部记忆。`winrank` 换的是聚合方式 —— min_mean 的均值会被少数几个窗口带走,
名次聚合不会。

多重攻击的校正 —— 这一条是关键,不要漏
--------------------------------------
试了六个攻击再挑最显著的那个,会把 I 类错误抬上去。但这个设计给了免费的解决办法:
零假设下 26 个 include 模型对目标 t 是【可交换的】(base 排除了全部 26 个目标,所以
每个 include_j 见过 j、没见过 t;成员那一个在零假设下并不特殊)。于是

    对每个攻击 a,把 26 个候选发布按「像成员的程度」排名 -> rank_a(c)
    组合统计量 R(c) = min_a rank_a(c)            (即「它在任一攻击下最好的名次」)
    p_combined = #{c: R(c) <= R(mem)} / 26

这个 p 对「取了六个攻击的最好值」是精确校正过的,因为非成员候选走的是同一道手续。
分辨率仍然是 1/26 = 0.03846,所以 p<0.05 等价于「没有任何非成员候选在任一攻击下
排得和成员一样靠前」。

单攻击 p 与 membership_null.py 的一致性
---------------------------------------
`min_mean` 就是 membership_null.py 的口径,kmin 也按同样办法(把 base 计入裁剪尺寸,
但不计算它的距离 —— base 项在 p 值里精确抵消)。脚本会把两边的 p 对一遍并打出分歧;
浮点上 `d[base]-d[o] >= d[base]-d[mem]` 与 `d[o] <= d[mem]` 只在并列处可能差一名,
所以允许 ±1 的差异,超过就是真的错了。

    bash scripts/pbs/dev/launch_attacks_alt.sh      # 每个 (cell, arm) 一个作业
    python scripts/attacks_alt.py --merge
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cgmoutlier._env import check as _envcheck                       # noqa: E402
_envcheck()
from cgmoutlier.data.cohort import load as load_cohort               # noqa: E402
from cgmoutlier.attack.statistic import window_distances, _match, _flat  # noqa: E402

CELLS = {
    "d1_c1/ours":         "results/runs/loo_igfm_priv_d1_c1",
    "d1_c1/backbone":     "results/runs/loo_igfm_d1_c1",
    "d1_c1/dimts":        "results/runs/matrix_d1_c1",
    "d1_c1/copy_paste":   "results/runs/cp_matrix_d1_c1",
    "d1_c1/diffwave":     "results/runs/bl_diffwave_d1_c1",
    "d1_c1/fourierdiff":  "results/runs/bl_fourier_diff_d1_c1",
    "d1_c1/diffusionts":  "results/runs/bl_diffusion_ts_d1_c1",
    "d1_c2/ours":         "results/runs/loo_igfm_priv_d1_c2",
    "d1_c2/backbone":     "results/runs/loo_igfm_d1_c2",
    "d1_c2/dimts":        "results/runs/matrix_d1_c2",
    "d1_c2/copy_paste":   "results/runs/cp_matrix_d1_c2",
    "d1_c2/diffwave":     "results/runs/bl_diffwave_d1_c2",
    "d1_c2/fourierdiff":  "results/runs/bl_fourier_diff_d1_c2",
    "d1_c2/diffusionts":  "results/runs/bl_diffusion_ts_d1_c2",
    "d7_c1/ours":         "results/runs/loo_igfm_priv_d7_c1",
    "d7_c1/dimts":        "results/runs/matrix_d7_c1",
    "d7_c1/copy_paste":   "results/runs/cp_matrix_d7_c1",
}
ATTACKS = ["min_mean", "min_min", "min_q10", "mean_mean", "nnratio", "winrank"]
DESIGN = Path("results/matrix/design/rep1")
OUTDIR = Path("results/matrix/attacks_alt")
SEED = 2026


def knn2(R: np.ndarray, S: np.ndarray, chunk: int = 8192):
    """每个 R 窗口到 S 的最近与次近距离。

    和 `attack.statistic.window_distances` 逐位同一个核:同样的展开式
    ||x||^2+||s||^2-2x.s、同样除以 sqrt(F)、同样 float32 输入 / float64 累加。
    所以这里的 d1 和那边 set_reduce="min" 的输出是同一个数,`min_mean` 才能和
    membership_null.py 对得上。
    """
    Rf, Sf = _flat(R), _flat(S)
    if Rf.shape[1] != Sf.shape[1]:
        raise ValueError(f"real dim {Rf.shape[1]} != synthetic dim {Sf.shape[1]}")
    if Sf.shape[0] < 2:
        raise ValueError("次近邻需要发布集至少 2 个样本")
    scale = np.sqrt(np.float32(Rf.shape[1]))
    r2 = (Rf ** 2).sum(1, keepdims=True)
    b1 = np.full(Rf.shape[0], np.inf, np.float64)
    b2 = np.full(Rf.shape[0], np.inf, np.float64)
    for i in range(0, Sf.shape[0], chunk):
        B = Sf[i:i + chunk]
        d2 = r2 + (B ** 2).sum(1)[None, :] - 2.0 * (Rf @ B.T)
        d = np.sqrt(np.clip(d2, 0.0, None)) / scale
        if d.shape[1] >= 2:
            part = np.partition(d, 1, axis=1)[:, :2]
            c1, c2 = part[:, 0], part[:, 1]
        else:                                    # 最后一块只剩 1 列
            c1, c2 = d[:, 0], np.full(d.shape[0], np.inf)
        # {b1<=b2} 与 {c1<=c2} 合并后的两个最小值
        nb1 = np.minimum(b1, c1)
        nb2 = np.minimum(np.maximum(b1, c1), np.minimum(b2, c2))
        b1, b2 = nb1, nb2
    return b1, b2


def run(cell_arm: str) -> dict:
    cell, arm = cell_arm.split("/")
    tree = Path(CELLS[cell_arm])
    design = json.loads((DESIGN / "design.json").read_text())
    pairs = design["pairs"]
    names = ["base"] + [p["member"] for p in pairs]
    members = [p["member"] for p in pairs]

    paths = {n: tree / n / "samples.npy" for n in names}
    missing = [n for n in names if not paths[n].exists()]
    if missing:
        raise SystemExit(f"[atk] {cell_arm}: 缺 {len(missing)} 个模型,不跑半张表")

    X, sids, _ = load_cohort(f"data/cohort/matrix_{cell}")
    sids = np.asarray([str(s) for s in sids])
    S = {n: np.load(paths[n], mmap_mode="r") for n in names}
    kmin = min(len(v) for v in S.values())       # 把 base 计入,和 membership_null 一致
    if kmin < 2:
        raise SystemExit(f"[atk] {cell_arm}: kmin={kmin},次近邻算不了")
    print(f"[atk] {cell_arm}: 26 个候选发布(base 不参与距离,p 值里精确抵消),"
          f"统一裁到 K={kmin:,}", flush=True)

    idx = {n: j for j, n in enumerate(members)}   # 候选在 26 里的位置
    rows = []
    for i, p in enumerate(pairs, 1):
        t, grp, mem = str(p["target"]), p["group"], p["member"]
        R = np.ascontiguousarray(np.asarray(X)[sids == t], np.float32)
        if len(R) == 0:
            raise SystemExit(f"[atk] {cell}: 目标 {t} 在 cohort 里没有窗口")
        nw = len(R)
        D1 = np.empty((26, nw))                   # 逐窗口最近邻,给 winrank 用
        s = {a: np.empty(26) for a in ATTACKS}
        for n in members:
            Sn, _, k = _match(np.asarray(S[n], np.float32),
                              np.empty((kmin,) + S[n].shape[1:], np.float32),
                              t, SEED, True)
            if k != kmin:
                raise SystemExit(f"[atk] {cell_arm}: {n} 裁到 {k} != {kmin}")
            d1, d2 = knn2(R, Sn)
            dmean = window_distances(R, Sn, set_reduce="mean")
            j = idx[n]
            D1[j] = d1
            s["min_mean"][j]  = d1.mean()
            s["min_min"][j]   = d1.min()
            s["min_q10"][j]   = np.quantile(d1, 0.10)
            s["mean_mean"][j] = dmean.mean()
            s["nnratio"][j]   = np.mean(d1 / np.maximum(d2, 1e-12))
        # winrank:逐窗口把 26 个发布按距离排名,再对窗口取平均归一化名次
        order = np.argsort(np.argsort(D1, axis=0, kind="stable"), axis=0)   # (26, nw)
        s["winrank"] = order.mean(1) / 25.0

        # 每个攻击下,26 个候选按「越小越像成员」的名次(1 = 最像)
        rank = {}
        for a in ATTACKS:
            v = s[a]
            rank[a] = np.array([int((v <= v[j]).sum()) for j in range(26)])
        jm = idx[mem]
        per = {a: dict(stat_member=float(s[a][jm]),
                       stat_null_median=float(np.median(np.delete(s[a], jm))),
                       rank=int(rank[a][jm]),
                       p_emp=float(rank[a][jm]) / 26.0) for a in ATTACKS}
        Rmin = np.min(np.stack([rank[a] for a in ATTACKS]), axis=0)
        p_comb = float((Rmin <= Rmin[jm]).sum()) / 26.0
        best = min(ATTACKS, key=lambda a: rank[a][jm])
        rows.append(dict(target=t, group=grp, n_windows=int(nw),
                         attacks=per, p_combined=p_comb,
                         best_attack=best,
                         p_best_uncorrected=per[best]["p_emp"]))
        print(f"[atk] {cell_arm} {i:2d}/26 {t:14s} {grp:8s} " +
              " ".join(f"{a}={per[a]['p_emp']:.3f}" for a in ATTACKS) +
              f" | best={best} comb={p_comb:.3f}", flush=True)

    summary = {a: sum(1 for r in rows if r["attacks"][a]["p_emp"] < 0.05)
               for a in ATTACKS}
    summary["combined_corrected"] = sum(1 for r in rows if r["p_combined"] < 0.05)
    summary["any_uncorrected"] = sum(1 for r in rows
                                     if r["p_best_uncorrected"] < 0.05)
    print(f"\n[atk] === {cell_arm} 检出数 /26 ===")
    for a in ATTACKS:
        print(f"   {a:10s} {summary[a]:2d}")
    print(f"   {'任一(未校正)':10s} {summary['any_uncorrected']:2d}   <- 会高估")
    print(f"   {'组合(已校正)':10s} {summary['combined_corrected']:2d}   <- 报这个")

    check = _crosscheck(cell_arm, rows)
    print(flush=True)
    return dict(cell=cell, arm=arm, kmin=int(kmin), seed=SEED, attacks=ATTACKS,
                rows=rows, summary=summary, crosscheck_min_mean=check)


def _crosscheck(cell_arm, rows) -> dict:
    """min_mean 必须复现 membership_null.json 的 p;不一致就是有东西错了。"""
    f = Path("results/matrix/membership_null.json")
    if not f.exists():
        return dict(status="没有 membership_null.json,跳过")
    ref = json.loads(f.read_text()).get(cell_arm)
    if ref is None:
        return dict(status=f"membership_null.json 里没有 {cell_arm}")
    by_t = {r["target"]: r["p_emp"] for r in ref}
    diff = []
    for r in rows:
        a = r["attacks"]["min_mean"]["p_emp"]
        b = by_t.get(r["target"])
        if b is None:
            continue
        if abs(a - b) > 1.5 / 26.0:                      # 超过一名的分歧 = 真的错了
            diff.append(dict(target=r["target"], here=a, membership_null=b))
    if diff:
        print(f"[atk] !! min_mean 与 membership_null 分歧 {len(diff)} 个: {diff[:3]}",
              flush=True)
    else:
        print(f"[atk] min_mean 与 membership_null.json 一致(容差 1 名)", flush=True)
    return dict(status="ok" if not diff else "MISMATCH", n_mismatch=len(diff),
                detail=diff[:10])


def merge() -> int:
    parts = [p for p in sorted(OUTDIR.glob("*.json"))]
    if not parts:
        raise SystemExit(f"[atk] {OUTDIR} 下没有分片")
    merged = {}
    for p in parts:
        d = json.loads(p.read_text())
        merged[f"{d['cell']}/{d['arm']}"] = d
    dest = Path("results/matrix/attacks_alt.json")
    dest.write_text(json.dumps(merged, indent=1))
    print(f"[atk] 合并 {len(parts)} 个分片 -> {dest}\n")
    hdr = f"{'cell/arm':22s}" + "".join(f"{a:>11s}" for a in ATTACKS) + \
          f"{'组合校正':>12s}"
    print(hdr)
    for k in sorted(merged):
        s = merged[k]["summary"]
        print(f"{k:22s}" + "".join(f"{s[a]:>11d}" for a in ATTACKS) +
              f"{s['combined_corrected']:>12d}")
    bad = [k for k, v in merged.items()
           if v.get("crosscheck_min_mean", {}).get("status") == "MISMATCH"]
    if bad:
        print(f"\n[atk] !! 这些组合的 min_mean 对不上 membership_null: {bad}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell")
    ap.add_argument("--arm")
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge()
    if not (a.cell and a.arm):
        raise SystemExit("要么 --cell d1_c1 --arm ours,要么 --merge")
    combo = f"{a.cell}/{a.arm}"
    if combo not in CELLS:
        raise SystemExit(f"没有这个组合: {combo}\n可选: {sorted(CELLS)}")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    res = run(combo)
    dest = OUTDIR / f"{a.cell}_{a.arm}.json"
    dest.write_text(json.dumps(res, indent=1))
    print(f"[atk] 写出 {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
