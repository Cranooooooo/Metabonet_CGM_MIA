#!/usr/bin/env python
"""发布后处理的【隐私侧】数字 —— 论文里唯一只报了效用、没报隐私的那一刀。

`scripts/clinical_after_strip.py` 量了 level-stripping 和 re-offset 的【临床代价】
(results/clinical/after_strip.json),但它们的【隐私收益】从来没有算过。稿件自己在
02_results.tex 里标着 `PENDING PRIVACY RESULT`。提一个缓解手段却不给它的隐私数字,
论证是断的 —— 这个脚本补上那一半。

和 mechanism_null.py 的区别 —— 两个不同的问题,不要混
----------------------------------------------------
* `mechanism_null.py` 把变换【同时】作用在真实窗口和合成窗口上,问的是「身份信号
  住在哪个表示里」。那是机制分析。真实数据被变换是因为那里在换【攻击所用的表示】。
* 这里只把变换作用在【发布出去的合成数据】上,真实窗口保持原样 —— 攻击者手里的就是
  原始真实记录,保管方能动的只有自己发布的那一份。这才是「后处理能不能救一个会泄漏
  的发布」这个运营问题,也是论文把 re-offset 当缓解措施提出时隐含的那个问题。

把变换也加到真实侧会把这个问题悄悄换成机制问题,并且会【高估】缓解效果,因为它同时
削弱了攻击者的查询。所以这里 R 绝不变换。

零假设
------
沿用 membership_null.py:base 训练时排除了全部 26 个目标,所以对目标 t 而言每一个
include_j(j != t)都是合法【非成员】模型 —— 它见过 j,没见过 t。盘上现成 25 个抽样。

经验 p 里 base 项【精确抵消】:
    null >= obs  <=>  d[base]-d[o] >= d[base]-d[mem]  <=>  d[o] <= d[mem]
所以这里根本不算 base 的距离(省 1/27 的机器时间,也少一个混淆项),但 kmin 仍然把
base 计入,好让裁剪尺寸和 membership_null.json 逐位一致、p 值可以交叉核对。

p = (#{o: d[o] <= d[mem]} + 1) / 26,分辨率 1/26 = 0.03846。
所以「p < 0.05」等价于「25 个非成员没有一个比成员更近」,这就是稿件 AUTHOR CHECK
里问的那个「rank resolution 1/26」的确切含义。

变换只碰 CGM 通道
-----------------
`clinical_after_strip.py` 是在 `channel_raw(..., "CGM")` 上做的,即只有葡萄糖通道,
单位 mg/dL。这里在归一化空间的通道 0 上做同一件事(线性变换,剥离/重配水平与归一化
可交换),所以隐私数字和临床数字量的是【同一个操作】。d1_c2 的 basal 通道原样发布。

顺序:先 _match 裁到 kmin,再后处理。re-offset 是在被比较的那一批里做水平置换,
所以这批的水平边缘分布逐值不变 —— 与临床侧口径一致。

后处理对【每一个】发布都施加(成员的和 25 个非成员的),因为保管方是对整批发布做
后处理,不是只对某一个;只处理成员那一份会凭空造出一个不存在的对照。

    bash scripts/pbs/dev/launch_mitigation_null.sh          # 9 个 (cell, arm) 作业
    python scripts/mitigation_null.py --merge               # 全部回来之后合并
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from cgmoutlier._env import check as _envcheck                       # noqa: E402
_envcheck()
from cgmoutlier.data.cohort import load as load_cohort               # noqa: E402
from cgmoutlier.attack.statistic import window_distances, _match     # noqa: E402

ARMS = {
    "ours":       "results/runs/loo_igfm_priv_{cell}",
    "dimts":      "results/runs/matrix_{cell}",
    "copy_paste": "results/runs/cp_matrix_{cell}",
}
CELLS = ("d1_c1", "d1_c2", "d7_c1")
DESIGN = Path("results/matrix/design/rep1")
OUTDIR = Path("results/matrix/mitigation_null")
SEED = 2026
CGM_CH = 0          # manifest.channel_constants 的第 0 项就是 CGM,见 data/cohort/matrix_*/manifest.json


def _release_seed(cell: str, arm: str, name: str) -> int:
    """每个发布一个自己的置换种子,定死可复现。

    用 sha1 而不是 Python 的 hash:str 的 hash 每进程加盐,否则同样的文件两次调用
    会给出不同的置换(statistic._match 里同一个理由)。
    """
    h = hashlib.sha1(f"reoffset|{cell}|{arm}|{name}".encode()).digest()
    return int.from_bytes(h[:4], "big")


def _identity(G, seed):
    return G


def _strip(G, seed):
    """只剥离 CGM 通道每个窗口的水平。与 clinical_after_strip._strip 同义。"""
    G = np.array(G, np.float32, copy=True)
    G[:, :, CGM_CH] -= G[:, :, CGM_CH].mean(1, keepdims=True)
    return G


def _reoffset(G, seed):
    """剥离水平,再从【同一批发布】的水平分布里置换重配。

    用置换而不是重新抽样:整批的水平边缘分布逐值不变,变的只是「哪个水平配给哪条
    曲线」。与 clinical_after_strip._reoffset / leak_locus._reoffset 同义。
    """
    rng = np.random.default_rng(seed)
    G = np.array(G, np.float32, copy=True)
    mu = G[:, :, CGM_CH].mean(1, keepdims=True)          # (N, 1)
    G[:, :, CGM_CH] = G[:, :, CGM_CH] - mu + mu[rng.permutation(len(G))]
    return G


# ⚠️ level_meanshift 不等于 clinical_after_strip 的 level_stripped:那边在 mg/dL 空间
# 剥离,窗口均值落在 0 mg/dL;这边在归一化空间剥离,反归一化后落在 mean_mgdl=145.94。
# 两者差 mean_mgdl/(zclip*sd)=0.506 个归一化单位,而数据范围只有 [-1,1] —— 四分之一
# 动态范围。因为变换只作用在合成侧、真实侧不动,这个偏移在距离里不抵消(等价于平移
# 查询点,最近邻会变)。所以【不要】把这一栏和临床侧的 level_stripped 配成一对。
# reoffset 两边是精确等价的(代数:(x-x̄+x̄_perm)*zclip*sd+mean == G-Ḡ+Ḡ_perm),可以配对。
VARIANTS = {"released": _identity, "level_meanshift": _strip, "reoffset": _reoffset}


def run(cell: str, arm: str) -> dict:
    tree = Path(ARMS[arm].format(cell=cell))
    design = json.loads((DESIGN / "design.json").read_text())
    pairs = design["pairs"]
    names = ["base"] + [p["member"] for p in pairs]

    paths = {n: tree / n / "samples.npy" for n in names}
    missing = [n for n in names if not paths[n].exists()]
    if missing:
        raise SystemExit(f"[mit] {cell}/{arm}: 缺 {len(missing)} 个模型 "
                         f"(如 {missing[:3]}),不跑半张表")

    X, sids, man = load_cohort(f"data/cohort/matrix_{cell}")
    sids = np.asarray([str(s) for s in sids])
    C = int(np.asarray(X).shape[2])
    if not (0 <= CGM_CH < C):
        raise SystemExit(f"[mit] {cell}: 通道数 {C},CGM_CH={CGM_CH} 越界")

    S = {n: np.load(paths[n], mmap_mode="r") for n in names}
    # kmin 把 base 也计入,好和 membership_null.json 的裁剪尺寸逐位一致
    kmin = min(len(v) for v in S.values())
    members = [p["member"] for p in pairs]
    print(f"[mit] {cell}/{arm}: {len(names)} 个释放(base 不参与距离,p 值里精确抵消),"
          f"统一裁到 K={kmin:,},通道 {C}", flush=True)

    out = {}
    for vname, fn in VARIANTS.items():
        rows = []
        for i, p in enumerate(pairs, 1):
            t, grp, mem = str(p["target"]), p["group"], p["member"]
            R = np.ascontiguousarray(np.asarray(X)[sids == t], np.float32)   # 真实侧【不】变换
            if len(R) == 0:
                raise SystemExit(f"[mit] {cell}: 目标 {t} 在 cohort 里没有窗口")
            dm = {}
            for n in members:
                Sn, _, k = _match(np.asarray(S[n], np.float32),
                                  np.empty((kmin,) + S[n].shape[1:], np.float32),
                                  t, SEED, True)
                if k != kmin:
                    raise SystemExit(f"[mit] {cell}/{arm}: {n} 裁到 {k} != {kmin}")
                dm[n] = float(window_distances(R, fn(Sn, _release_seed(cell, arm, n)),
                                               set_reduce="min").mean())
            others = [q["member"] for q in pairs if q["member"] != mem]
            ref = float(np.mean([dm[o] for o in others]))
            gap = ref - dm[mem]                                   # 不依赖 base
            null = np.array([ref - dm[o] for o in others])        # 25 个真零假设抽样
            p_emp = float((null >= gap).sum() + 1) / (len(null) + 1)
            z = float((gap - null.mean()) / (null.std(ddof=1) + 1e-12))
            rows.append(dict(target=t, group=grp, n_windows=int(len(R)),
                             d_member=dm[mem], loo_ref=ref, loo_gap=gap,
                             null_mean=float(null.mean()),
                             null_sd=float(null.std(ddof=1)),
                             z=z, p_emp=p_emp))
            print(f"[mit] {cell}/{arm} {vname:9s} {i:2d}/26 {t:14s} {grp:8s} "
                  f"gap={gap:+.5f} z={z:+.2f} p={p_emp:.3f}", flush=True)
        nsig = sum(1 for r in rows if r["p_emp"] < 0.05)
        no = sum(1 for r in rows if r["p_emp"] < 0.05 and r["group"] == "outlier")
        nc = nsig - no
        out[vname] = dict(rows=rows, n_sig=nsig, sig_outlier=no, sig_control=nc,
                          median_gap=float(np.median([r["loo_gap"] for r in rows])))
        print(f"[mit] === {cell}/{arm} {vname}: 显著 {nsig}/26 "
              f"(离群 {no}/13 对照 {nc}/13) gap 中位 "
              f"{out[vname]['median_gap']:+.5f} ===\n", flush=True)

    print(f"[mit] {cell}/{arm} 小结  released {out['released']['n_sig']}/26 -> "
          f"level_meanshift {out['level_meanshift']['n_sig']}/26 -> "
          f"reoffset {out['reoffset']['n_sig']}/26", flush=True)
    return dict(cell=cell, arm=arm, kmin=int(kmin), n_channels=C,
                cgm_channel=CGM_CH, seed=SEED, variants=out)


def merge() -> int:
    parts = sorted(OUTDIR.glob("*.json"))
    parts = [p for p in parts if p.name != "mitigation_null.json"]
    if not parts:
        raise SystemExit(f"[mit] {OUTDIR} 下没有分片,先跑 (cell, arm) 作业")
    merged = {}
    for p in parts:
        d = json.loads(p.read_text())
        merged[f"{d['cell']}/{d['arm']}"] = d
    dest = Path("results/matrix/mitigation_null.json")
    dest.write_text(json.dumps(merged, indent=1))
    print(f"[mit] 合并 {len(parts)} 个分片 -> {dest}\n")
    print(f"{'cell/arm':22s}{'released':>10s}{'lvl_shift':>10s}{'reoffset':>10s}")
    for k in sorted(merged):
        v = merged[k]["variants"]
        print(f"{k:22s}" + "".join(f"{v[n]['n_sig']:>7d}/26" for n in
                                   ("released", "level_meanshift", "reoffset")))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=CELLS)
    ap.add_argument("--arm", choices=sorted(ARMS))
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    if a.merge:
        return merge()
    if not (a.cell and a.arm):
        raise SystemExit("要么 --cell X --arm Y,要么 --merge")
    OUTDIR.mkdir(parents=True, exist_ok=True)
    res = run(a.cell, a.arm)
    dest = OUTDIR / f"{a.cell}_{a.arm}.json"
    dest.write_text(json.dumps(res, indent=1))
    print(f"[mit] 写出 {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
