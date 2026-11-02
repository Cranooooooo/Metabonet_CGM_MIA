#!/usr/bin/env python
"""临床指标的【逐窗口】明细 + 低血糖事件结构 + 昼夜分段 + 指标字典。

为什么要有这个
--------------
`clinical_after_strip.py` 只存了每个指标的分布摘要(median/IQR/mean/sd + KS/W),
`results/clinical/table.json` 只存了 mean/sd。画 Fig. 2 要的东西摘要里都没有:
  * 低血糖负担的尾部 —— 零低血糖窗口的比例、非零负担的分布;
  * 联合表型 —— mean-CV、TIR-TBR 在同一条曲线里的关系;
  * 事件结构 —— 相同的 %T<70 可以是一次长事件,也可以是几次短事件。
所以这里逐窗口落盘,图和表都从这张长表里取,不再各算各的。

指标来源:`scripts/cgm_clinical_metrics.full_battery`,和 after_strip / table.json
是同一份实现,一个字都没改。其中 `all_metrics` 是 Moscardó et al. 2020 按判别比
排序的那组 —— 一天窗口上恰好 20 项(MODD/ADRR 需要多天,d1 上不存在),这就是
正文「二十项」的出处;`EXTRA` 是另外 13 项临床报告常见指标。字典里逐项标明。

新增(本脚本自己的,不在 cgm_clinical_metrics 里)
------------------------------------------------
事件:共识定义(Danne 2017 / Battelino 2023):越限连续 >= 15 min(3 个读数)
      开始一个事件,回到限内连续 >= 15 min 才结束;中间 < 15 min 的回升不拆事件。
      hypo70 = <70(一级事件,包含跌破 54 的那些),hypo54 = <54(二级)。两者是嵌套的,
      【不能相加】。高血糖事件 = >250 连续 >= 15 min。
      时长 = 事件内首个到最后一个越限读数的跨度(含其中 < 15 min 的回升),每读数 5 min。
      所以 hypo70_min 不等于 %T<70 x 14.4。
      窗口边界:边界处的越限段也要 >= 3 个读数才算事件(和内部同一标准);碰到第一个或
      最后一个读数的事件照常计数,时长只算窗口内部分,并单独记入 *_censored_n。
      一天窗口上跨午夜的夜间事件会被截断 —— 真假两边窗口长度相同,比较是公平的,但
      事件次数、最长时长的绝对值有偏,d1 与 d7 之间不可直接比(要比请除以天数)。
昼夜:每个窗口从当天 00:00 起切(cohort.py 按 date.floor("D") 取整天,d7 是 7 个
      连续整天,seams=0),所以第 k 个点 = 当天 (k mod 288) x 5 min。夜间 = 00:00-06:00。
      ⚠️ 前提是源数据时间戳是当地时间,这一点未核实,而且离群组(10 Loop / 3 DCLP)
      和对照组(3 Loop / 10 DCLP3)的来源研究不同,任何按研究的时区差异都会和分组混在
      一起。所以另存 24 个逐小时均值 h00..h23:用任何昼夜结论之前,先按研究检查夜间
      低谷和黎明前上升是否落在当地清晨。
      合成窗口上的「时刻」是生成器从对齐的训练窗口里学到的【位置】,只能读成「位置
      条件下的保真度」,不是真的时钟;copy_paste 在这一项上必须和真实一致。

真实参照:data/cohort/matrix_{cell} 是全部 506 人(含 26 个目标和 5 个被排除者),
      与 after_strip / table.json 一致,正文已引用的数都建立在它上面。但生成器只见过
      475 人的背景,所以每条真实窗口带 `role` 列(background/outlier/control/excluded),
      图里应以 background 为主参照,506 人版本作敏感性对照。

越界值:zclip 反归一化的值域约 [-142, 434] mg/dL,真实数据受传感器限制(~40-400)。
      阈值类和事件类指标不受影响;SD/CV/MAG/MAGE/GVP/M-value/GRADE 会受影响。
      每个集合 <0、<40、>400 的读数占比写进 meta.json。

自检
----
对 after_strip.json 里已有的 (cell, 集合, 指标),逐窗口值的均值与中位数必须逐位复现
(相对误差 < 1e-9)。对不上就 MISMATCH 并非零退出。after_strip 只有 d1 两个 cell,
所以 d7_c1 【没有】逐位自检(meta.json 的 self_check 字段会写明)。table.json 的
IG-FM 列来源未入库,只报差异不判失败。

    qsub -v CELL=d1_c1 scripts/pbs/dev/clinical_windows.pbs     # 每个 cell 一个作业
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cgmoutlier._env import check as _envcheck                      # noqa: E402
_envcheck()
from cgmoutlier.data.cohort import load as load_cohort, channel_raw  # noqa: E402
import cgm_clinical_metrics as ccm                                   # noqa: E402

CELLS = ("d1_c1", "d1_c2", "d7_c1")
SETS = {                        # 与 clinical_after_strip.ARMS 同一批释放目录
    "ours":       "results/runs/loo_igfm_priv_{cell}/base",
    "dimts":      "results/runs/matrix_{cell}/base",
    "copy_paste": "results/runs/cp_matrix_{cell}/base",
}
DESIGN = Path("results/matrix/design/rep1/design.json")
OUTDIR = Path("results/clinical/windows")
DT = 5                          # min
PER_DAY = 288
NIGHT = (0, 72)                 # 00:00-06:00 的点位

# 单位与出处。名字必须和 full_battery 的输出逐字一致,脚本会核对。
UNITS = {
    "MAG": "mg/dL/h", "GVP %": "%", "J-index": "0.001 x (mg/dL)^2", "CONGA-1": "mg/dL",
    "SD": "mg/dL", "MAGE": "mg/dL", "CV %": "%", "%T<54": "%", "LBGI": "index",
    "%T<70": "%", "M-value": "index", "IGC": "index", "GRADE": "index",
    "%T70-180": "%", "HBGI": "index", "%T>180": "%", "%T>140": "%",
    "%GRADEhyper": "%", "平均血糖": "mg/dL", "%T>250": "%", "MODD": "mg/dL",
    "ADRR": "index", "GMI %": "%", "中位血糖": "mg/dL",
    "Lability Index": "(mg/dL)^2 (mean squared 1-h change)", "AARC": "mg/dL/min",
    "CONGA-2": "mg/dL", "CONGA-4": "mg/dL", "PGS(近似)": "index", "GRI": "0-100",
    "BGRI": "index", "%T70-140": "%", "%T70-160": "%", "%T50-140": "%",
    "%GRADEhypo": "%",
}
NOTES = {
    "MAG": "Mean Absolute Glucose change, sum|dG| / hours (Hermanides 2010). "
           "NOT MAGE. mg/dL/h; / 18.0182 gives mmol/L/h. On gap-free 5-min data AARC = MAG/60.",
    "MAGE": "Mean amplitude of excursions > 1 within-window SD between adjacent raw "
            "turning points, rises and falls both counted, no smoothing. Implementation-"
            "dependent; absolute values not comparable to literature MAGE.",
    "%T70-180": "Implemented as 70 <= G < 180 (half-open); consensus TIR is 70-180 inclusive.",
    "%T>180": "Implemented as G >= 180; consensus uses > 180.",
    "%T>250": "Implemented as G >= 250; consensus uses > 250.",
    "%T>140": "Implemented as G >= 140.",
    "%T<54": "G < 54 mg/dL, i.e. < 3.0 mmol/L (TBR level 2).",
    "%T<70": "G < 70 mg/dL; includes readings < 54 (TBR level 1 + 2).",
    "Lability Index": "Implemented as mean of squared 1-h differences, not Ryan 2004's "
                      "per-hour-per-week normalisation.",
    "PGS(近似)": "Three-component approximation of Peyser 2018 PGS, not the published formula.",
    "J-index": "0.001 x (mean + SD)^2 with mean, SD in mg/dL.",
}
EVENT_TAGS = (("hypo70", 70.0, True), ("hypo54", 54.0, True), ("hyper250", 250.0, False))
EVENT_UNITS = {}
for _tag, _thr, _b in EVENT_TAGS:
    EVENT_UNITS.update({f"{_tag}_n": "events", f"{_tag}_min": "min",
                        f"{_tag}_longest_min": "min", f"{_tag}_censored_n": "events"})
EVENT_UNITS.update({
    "night_%T<70": "%", "night_%T<54": "%", "day_%T<70": "%", "day_%T<54": "%",
    "night_mean": "mg/dL", "day_mean": "mg/dL",
    **{f"h{h:02d}": "mg/dL" for h in range(24)},       # 逐小时均值,供时区核查
})


def events(g: np.ndarray, thr: float, below: bool, k: int = 3):
    """一条曲线上的越限事件:(次数, 事件内总分钟, 最长一次分钟, 碰边界的次数)。

    开始:越限读数连续 >= k 个;结束:未越限读数连续 >= k 个。事件内部 < k 个读数的
    回升不拆事件,时长取首尾越限读数之间的跨度(含这些回升)。碰到窗口第一个或最后
    一个读数的事件记为截断(censored),照常计数。"""
    m = (g < thr) if below else (g > thr)
    if not m.any():
        return 0, 0.0, 0.0, 0
    d = np.diff(np.concatenate(([0], m.astype(np.int8), [0])))
    st, en = np.flatnonzero(d == 1), np.flatnonzero(d == -1)      # en 不含
    T = len(g)
    ev, cur = [], None                                             # cur = [start, last_end]
    for s, e in zip(st, en):
        if cur is not None and s - cur[1] < k:                     # 回升不足 k 个读数:同一事件
            cur[1] = e
            continue
        if cur is not None:
            ev.append(tuple(cur))
            cur = None
        if e - s >= k:                                             # 新事件需要一段 >= k 的越限
            cur = [s, e]
    if cur is not None:
        ev.append(tuple(cur))
    if not ev:
        return 0, 0.0, 0.0, 0
    durs = np.asarray([e - s for s, e in ev], float) * DT
    cens = sum(1 for s, e in ev if s == 0 or e == T)
    return len(ev), float(durs.sum()), float(durs.max()), cens


def extra_metrics(G: np.ndarray) -> dict[str, np.ndarray]:
    n, T = G.shape
    out = {k: np.zeros(n) for k in EVENT_UNITS}
    for i, g in enumerate(G):
        for tag, thr, below in EVENT_TAGS:
            c, tot, lon, cen = events(g, thr, below)
            out[f"{tag}_n"][i] = c
            out[f"{tag}_min"][i] = tot
            out[f"{tag}_longest_min"][i] = lon
            out[f"{tag}_censored_n"][i] = cen
    tod = np.arange(T) % PER_DAY
    hour = tod // 12
    for h in range(24):
        out[f"h{h:02d}"] = G[:, hour == h].mean(1)
    night = (tod >= NIGHT[0]) & (tod < NIGHT[1])
    Gn, Gd = G[:, night], G[:, ~night]
    out["night_%T<70"] = (Gn < 70).mean(1) * 100
    out["night_%T<54"] = (Gn < 54).mean(1) * 100
    out["day_%T<70"] = (Gd < 70).mean(1) * 100
    out["day_%T<54"] = (Gd < 54).mean(1) * 100
    out["night_mean"] = Gn.mean(1)
    out["day_mean"] = Gd.mean(1)
    return out


def table_for(G: np.ndarray) -> tuple[pd.DataFrame, list[tuple]]:
    battery = ccm.full_battery(G)
    cols = {n: np.asarray(v, float) for n, _g, _d, v in battery}
    cols.update(extra_metrics(G))
    return pd.DataFrame(cols), [(n, g, d) for n, g, d, _v in battery]


def _cgm(A, man) -> np.ndarray:
    G = np.asarray(channel_raw(A, man, "CGM"), np.float64)
    return G[..., 0] if G.ndim == 3 else G


def self_check(cell: str, frames: dict[str, pd.DataFrame]) -> tuple[list[str], int]:
    bad = []
    p = Path("results/clinical/after_strip.json")
    ref = json.loads(p.read_text()).get(cell) if p.exists() else None
    if ref is None:
        print(f"[cw] {cell}: after_strip.json 没有这个 cell,跳过逐位自检", flush=True)
        return bad, 0
    keymap = {"real": "real", **{s: f"{s}/released" for s in SETS}}
    n_checked = 0
    for s, df in frames.items():
        r = ref.get(keymap[s])
        if r is None:
            continue
        for metric, d in r.items():
            d = d.get("dist", d)
            if d is None:
                continue
            if metric not in df:
                bad.append(f"{cell}/{s}/{metric}: 新表里没有这一列")
                continue
            v = df[metric].to_numpy()
            v = v[np.isfinite(v)]
            for stat, new in (("mean", float(v.mean())), ("median", float(np.median(v)))):
                old = d[stat]
                if abs(new - old) > 1e-9 * max(1.0, abs(old)):
                    bad.append(f"{cell}/{s}/{metric}/{stat}: after_strip {old} 新 {new}")
                n_checked += 1
    print(f"[cw] {cell}: 对 after_strip 核对 {n_checked} 个统计量,不一致 {len(bad)}", flush=True)
    return bad, n_checked


def compare_table_json(cell: str, frames: dict[str, pd.DataFrame]) -> dict:
    """table.json 的 IG-FM 列从哪个释放来的不在库里 —— 只报差异,供溯源。"""
    p = Path("results/clinical/table.json")
    t = json.loads(p.read_text()).get(cell) if p.exists() else None
    if t is None:
        return {}
    col = {"real": "真实数据", "ours": "IG-FM(我们的)", "dimts": "DiM-TS(外部对手)",
           "copy_paste": "逐字照抄(自检)"}
    rep = {}
    for s, name in col.items():
        if s not in frames or name not in t["n"]:
            continue
        diffs = {}
        for metric, row in t["rows"].items():
            if name in row and metric in frames[s]:
                new = float(np.nanmean(frames[s][metric].to_numpy()))
                old = float(row[name][0])
                diffs[metric] = dict(table_json=old, this=new,
                                     rel=abs(new - old) / max(1e-12, abs(old)))
        rep[s] = dict(n_table_json=int(t["n"][name]), n_this=int(len(frames[s])),
                      max_rel=max((d["rel"] for d in diffs.values()), default=None),
                      metrics=diffs)
        mr = rep[s]["max_rel"]
        print(f"[cw] {cell}/{s}: 对 table.json 均值最大相对差 "
              f"{'—' if mr is None else f'{mr:.2e}'} "
              f"(n {rep[s]['n_table_json']} vs {rep[s]['n_this']})", flush=True)
    return rep


def run(cell: str) -> int:
    X, sids, man = load_cohort(f"data/cohort/matrix_{cell}")
    sids = np.asarray([str(s) for s in sids])
    design = json.loads(DESIGN.read_text())
    grp = {str(p["target"]): p["group"] for p in design["pairs"]}
    bg = set(map(str, json.loads((DESIGN.parent / "jobs" / "base.json").read_text())["subjects"]))
    role = np.array([grp.get(s) or ("background" if s in bg else "excluded") for s in sids])

    def _range(A):
        return {"lt0": float((A < 0).mean()), "lt40": float((A < 40).mean()),
                "gt400": float((A > 400).mean())}

    frames, meta, ranges = {}, None, {}
    G = _cgm(X, man)
    print(f"[cw] {cell}: 真实 {G.shape};角色 "
          f"{dict(zip(*np.unique(role, return_counts=True)))}", flush=True)
    df, meta = table_for(G)
    df.insert(0, "subject_id", sids)
    df.insert(1, "role", role)
    frames["real"] = df
    ranges["real"] = _range(G)
    for s, tmpl in SETS.items():
        p = Path(tmpl.format(cell=cell)) / "samples.npy"
        if not p.exists():
            raise SystemExit(f"[cw] {cell}/{s}: 缺 {p},不出半张表")
        Gs = _cgm(np.asarray(np.load(p), np.float32), man)
        print(f"[cw] {cell}/{s}: {Gs.shape}  ({p})", flush=True)
        d, _ = table_for(Gs)
        d.insert(0, "subject_id", "")
        d.insert(1, "role", "synthetic")
        frames[s] = d
        ranges[s] = _range(Gs)
        print(f"[cw] {cell}/{s}: 越界读数占比 {ranges[s]}(如实保留,不裁剪)", flush=True)

    unknown = [n for n, _g, _d in meta if n not in UNITS]
    if unknown:
        raise SystemExit(f"[cw] 字典缺单位:{unknown}")

    bad, n_checked = self_check(cell, frames)
    for b in bad:
        print(f"[cw] MISMATCH {b}", flush=True)
    if bad:
        raise SystemExit(f"[cw] {cell}: {len(bad)} 处与 after_strip 不一致,不写出")

    long = pd.concat([f.assign(set=s, window=np.arange(len(f))) for s, f in frames.items()],
                     ignore_index=True)
    OUTDIR.mkdir(parents=True, exist_ok=True)
    dest = OUTDIR / f"{cell}.parquet"
    long.to_parquet(dest, index=False)

    moscardo = {n for n, _g, _d, _v in ccm.all_metrics(G[:2])}
    dictionary = []
    for n, g, dr in meta:
        # all_metrics 里 DR 为 None 的两项(平均血糖、%T>250)是参考指标,不是 Moscardó 排序的
        panel = ("extra" if n not in moscardo else
                 "Moscardo2020" if dr is not None else "all_metrics_reference")
        dictionary.append(dict(name=n, unit=UNITS[n], group=g, moscardo_DR=dr,
                               panel=panel, note=NOTES.get(n, "")))
    for n, u in EVENT_UNITS.items():
        dictionary.append(dict(name=n, unit=u, group="event/diurnal (this script)",
                               moscardo_DR=None, panel="new", note=""))
    side = dict(cell=cell, T=int(G.shape[1]),
                n_windows={s: int(len(f)) for s, f in frames.items()},
                sources={"real": f"data/cohort/matrix_{cell}",
                         **{s: t.format(cell=cell) for s, t in SETS.items()}},
                n_all_metrics=len(moscardo), n_battery=len(meta),
                self_check=(f"after_strip.json: {n_checked} mean/median statistics reproduced "
                            f"to 1e-9" if n_checked else
                            "NONE — after_strip.json has no entry for this cell"),
                out_of_range_fraction=ranges,
                real_roles={k: int(v) for k, v in zip(*np.unique(role, return_counts=True))},
                dictionary=dictionary,
                table_json_comparison=compare_table_json(cell, frames))
    (OUTDIR / f"{cell}.meta.json").write_text(json.dumps(side, indent=1, ensure_ascii=False))
    print(f"[cw] 写出 {dest}  ({len(long):,} 行 x {long.shape[1]} 列);"
          f"Moscardó 组 {len(moscardo)} 项 + 其余 {len(meta) - len(moscardo)} 项 + 事件/昼夜 "
          f"{len(EVENT_UNITS)} 项", flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=CELLS, required=True)
    return run(ap.parse_args().cell)


if __name__ == "__main__":
    raise SystemExit(main())
