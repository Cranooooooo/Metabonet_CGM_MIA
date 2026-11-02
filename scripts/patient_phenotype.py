#!/usr/bin/env python
"""逐患者表型总表:谁进了研究、为什么是「非典型」、血糖长什么样、被检出了没有。

Fig. 3(26 位目标的 CGM 表型与检出并排)和 Fig. 4(变换后仍被检出的是谁)都从
这里取数,不各自拼。只读已有结果,不训练、不打分。

「十三项」到底是什么 —— 写在这里免得再被读错
--------------------------------------------
非典型不是「13 项临床指标」。筛选是 `results/matrix/outliers/seed2026/`:
  * definitions.py 定义了 15 种方法,盘上有 14 种的得分(D12 自编码器从未打分);
    其中 E13 是记录天数的【阴性对照】,不是离群方法,不参与投票 -> 13 个投票候选
    (consensus.json 的 `candidates`);
  * 每种候选各自标出得分最高的 5%(`cut_n`=25/506);
  * 至少 `min_methods`=7 个候选同时标出 -> 该种子的共识离群(seed 2026 是 14 人);
  * 整套筛选在 4 个种子(2026/7/101/999)上各跑一次;设计的 13 个目标是
    `outliers/stability.json` 的 `always`:【4 个种子都】被共识标出的人。
    另有 5 个边缘者(1-3 个种子被标出:DCLP5/28、DCLP3/19、Loop/884、DCLP5/57、
    Loop/256)既不做目标也不进背景、不做对照;
  * 对照来自 `outliers/union_normals.json` 的 `clean`(390 人):任何种子、任何方法都
    没标出过的人,所以得票按构造为 0 —— 它们是「典型」的,不是随机的;再按记录
    天数 1:1 配给每个目标。
得票列用 seed 2026 的规则重算;`seeds_flagged` 列给出 4 个种子里被共识标出几次。
按表征分:A 组(A1 共识 8 项 Mahalanobis、A2 CV>36%、A3 5 个聚类代表、A4 共识 8 项
上的 Isolation Forest)建立在临床指标上;B 是形状 / DTW;C8、C10、E14 是原始 288 维
窗口上的分布距离(MMD / sliced-Wasserstein);只有 C9、D11 用了 TS2Vec 嵌入。
表里给每种方法的得分与在 506 人中的百分位,读者能看到每个人是被哪一类方法认定的。

⚠️ 研究来源混淆:离群 10 Loop / 3 DCLP,对照 10 DCLP3 / 3 Loop。「非典型」部分
就是「来自 Loop」(不同的 AID 系统、设备、人群)。Fig. 3 必须带 study 注释轨。

⚠️ 分叉路径:targets26 有约 60 个特征、26 个人、二值结局。Fig. 3 只做描述;任何
关联主张都要预先指定少数变量,并在 13 个配对内或用置换检验 + FDR,把 n_windows
当协变量(数据量本身驱动可检出性)。

输出(results/phenotype/)
------------------------
cohort506.csv       全部 506 人:角色(outlier/control/background/excluded)、配对与
                    配对伙伴、人口学、_clinical.parquet 的 12 项受试者级指标、14 种方法
                    得分与百分位、得票与被哪些方法标出(按 run.consensus 的规则对全部
                    506 人重算 —— consensus.json 只存了 >= 7 票的 14 人)。
targets26.csv       上表的 26 个目标,另加:真实窗口上逐窗口指标的受试者中位数
                    (d1_c1 与 d7_c1 各一套,来自 results/clinical/windows/);每个
                    (cell, arm) 的 p / z / 是否检出;DiM-TS 每个变换下的 p / z。
detection_long.csv  每个 (目标, 来源, cell, arm, 变体) 一行:p_emp / z / 是否检出。
                    来源 = membership_null | mitigation_null | mechanism_null | attacks_alt。
                    attacks_alt 的逐攻击行是【未校正】的(corrected=False);族校正的
                    是 variant=p_combined 那一行。

自检:membership_null 与 mitigation_null 的 `released`、attacks_alt 的 `min_mean`
是同一个检验,三者逐人的 p 必须一致;不一致就 MISMATCH 并非零退出。

    qsub scripts/pbs/dev/patient_phenotype.pbs     # 在 clinical_windows 与 mechanism_null 合并之后
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

OUTL = Path("results/matrix/outliers/seed2026")
DESIGN = Path("results/matrix/design/rep1")
WIN = Path("results/clinical/windows")
DEST = Path("results/phenotype")
METHODS = ["A1", "A2", "A3", "A4", "B5", "B6", "B7a", "B7b", "C8", "C9", "C10",
           "D11", "E13", "E14"]
# 进 targets26 的逐窗口指标:共识核心 + 波动 + 事件/昼夜。受试者级取中位数。
WIN_COLS = ["平均血糖", "SD", "CV %", "%T70-180", "%T<70", "%T<54", "%T>180", "%T>250",
            "MAG", "MAGE", "CONGA-1", "GVP %", "LBGI", "HBGI",
            "hypo70_n", "hypo70_min", "hypo70_longest_min", "hypo54_n", "hypo54_min",
            "hyper250_n", "night_%T<70", "day_%T<70"]


def cohort_table() -> tuple[pd.DataFrame, dict]:
    design = json.loads((DESIGN / "design.json").read_text())
    base = json.loads((DESIGN / "jobs" / "base.json").read_text())
    cons = json.loads((OUTL / "consensus.json").read_text())

    subj = pd.read_parquet("data/cohort/matrix_d1_c1/subjects.parquet").set_index("id")
    subj.index = subj.index.astype(str)
    df = subj.copy()
    df.insert(0, "study", [s.split("/")[0] for s in df.index])

    outl = [str(s) for s in design["outliers"]]
    ctrl = [str(s) for s in design["controls"]]
    bg = set(map(str, base["subjects"]))
    role = pd.Series("excluded", index=df.index)
    role[role.index.isin(bg)] = "background"
    role[role.index.isin(ctrl)] = "control"
    role[role.index.isin(outl)] = "outlier"
    df.insert(1, "role", role)
    if (role == "outlier").sum() != len(outl) or (role == "control").sum() != len(ctrl):
        raise SystemExit("[pheno] 设计里的目标不全在 subjects.parquet 里")
    if len(bg & set(outl + ctrl)):
        raise SystemExit("[pheno] 背景和目标有交集 —— 与设计的前提矛盾")

    pair_of, partner, pdays = {}, {}, {}
    for i, p in enumerate(design["matching"]["pairs"], 1):
        o, c = str(p["outlier"]), str(p["control"])
        pair_of[o] = pair_of[c] = i
        partner[o], partner[c] = c, o
        pdays[o], pdays[c] = p["outlier_days"], p["control_days"]
    df.insert(2, "pair", [pair_of.get(s, np.nan) for s in df.index])
    df.insert(3, "partner", [partner.get(s, "") for s in df.index])
    df.insert(4, "matched_days", [pdays.get(s, np.nan) for s in df.index])
    df.insert(5, "consensus_outlier", df.index.isin(list(map(str, cons["outliers"]))))

    clin = pd.read_parquet(OUTL / "_clinical.parquet")
    clin.index = clin.index.astype(str)
    df = df.join(clin.add_prefix("subj_"), how="left")

    scores = {}
    for m in METHODS:
        s = pd.read_parquet(OUTL / f"{m}.parquet").set_index("id")["score"]
        s.index = s.index.astype(str)
        scores[m] = s
        df[f"score_{m}"] = s
        df[f"pct_{m}"] = s.rank(pct=True) * 100
    miss = df[[f"score_{m}" for m in METHODS]].isna().any(axis=1).sum()
    if miss:
        raise SystemExit(f"[pheno] {miss} 人缺某种方法的得分")

    # 得票:consensus.json 只存了 >= min_methods 的人。按 run.consensus 同一规则
    # (每个候选取 nlargest(cut_n))对全部 506 人重算,再和它存下的逐位对照。
    cand, cut = list(cons["candidates"]), int(cons["cut_n"])
    top = {m: set(scores[m].nlargest(cut).index) for m in cand}
    df["votes"] = [sum(s in top[m] for m in cand) for s in df.index]
    df["flagged_by"] = [",".join(m for m in cand if s in top[m]) for s in df.index]
    bad = [s for s, v in cons["votes"].items() if int(df.at[s, "votes"]) != int(v)]
    bad += [s for s, f in cons["flagged_by"].items() if df.at[s, "flagged_by"] != ",".join(f)]
    hist = df.loc[df.votes > 0, "votes"].value_counts().sort_index()
    if {str(k): int(v) for k, v in hist.items()} != cons["histogram"]:
        bad.append(f"得票直方图 {hist.to_dict()} != consensus.json {cons['histogram']}")
    if bad:
        raise SystemExit(f"[pheno] 重算的得票与 consensus.json 不一致:{bad[:5]}")
    print(f"[pheno] 得票对全部 506 人重算,逐位复现 consensus.json 的 14 人与直方图", flush=True)

    stab = json.loads((OUTL.parent / "stability.json").read_text())
    df["seeds_flagged"] = [int(stab["counts"].get(s, 0)) for s in df.index]
    if sorted(map(str, stab["always"])) != sorted(outl):
        raise SystemExit("[pheno] stability.json 的 always 与设计的 13 个目标不一致")
    clean = set(map(str, json.loads((OUTL.parent / "union_normals.json").read_text())["clean"]))
    if not set(ctrl) <= clean or df.loc[ctrl, "votes"].any():
        raise SystemExit("[pheno] 有对照不在 union_normals.clean 里或得票非 0 —— 与设计前提矛盾")

    info = dict(candidates=cons["candidates"], min_methods=cons["min_methods"],
                cut_n=cons["cut_n"], cut_pct=cons["cut_pct"],
                n_consensus=len(cons["outliers"]), n_design_outliers=len(outl),
                consensus_not_in_design=sorted(set(map(str, cons["outliers"])) - set(outl)),
                control_votes={int(k): int(v) for k, v in df.loc[ctrl, "votes"].value_counts().sort_index().items()},
                study_by_role=pd.crosstab(df.role, df.study).to_dict(orient="index"),
                roles=role.value_counts().to_dict())
    return df, info


def window_medians(cell: str, ids: list[str]) -> pd.DataFrame:
    p = WIN / f"{cell}.parquet"
    if not p.exists():
        raise SystemExit(f"[pheno] 缺 {p} —— 先跑 clinical_windows")
    w = pd.read_parquet(p)
    w = w[(w["set"] == "real") & (w["subject_id"].isin(ids))]
    g = w.groupby("subject_id")
    out = g[WIN_COLS].median()
    out["n_windows"] = g.size()
    out["frac_windows_any_hypo70_event"] = g["hypo70_n"].apply(lambda v: float((v > 0).mean()))
    return out.add_prefix(f"{cell}_")


def detection_long() -> pd.DataFrame:
    rows = []
    mn = json.loads(Path("results/matrix/membership_null.json").read_text())
    for key, lst in mn.items():
        cell, arm = key.split("/")
        for r in lst:
            rows.append(dict(target=r["target"], group=r["group"], source="membership_null",
                             cell=cell, arm=arm, variant="released",
                             p_emp=r["p_emp"], z=r["z"]))
    mit = json.loads(Path("results/matrix/mitigation_null.json").read_text())
    for key, d in mit.items():
        cell, arm = key.split("/")
        for v, vd in d["variants"].items():
            for r in vd["rows"]:
                rows.append(dict(target=r["target"], group=r["group"], source="mitigation_null",
                                 cell=cell, arm=arm, variant=v, p_emp=r["p_emp"], z=r["z"]))
    mech = json.loads(Path("results/matrix/mechanism_null.json").read_text())
    for cell, d in mech.items():
        for t, td in d.items():
            if "rows" not in td:
                raise SystemExit("[pheno] mechanism_null.json 还是旧的汇总版 —— 先 --merge 逐人版")
            for r in td["rows"]:
                rows.append(dict(target=r["target"], group=r["group"], source="mechanism_null",
                                 cell=cell, arm="dimts", variant=t, p_emp=r["p_emp"], z=r["z"]))
    atk = json.loads(Path("results/matrix/attacks_alt.json").read_text())
    for key, d in atk.items():
        cell, arm = key.split("/")
        for r in d["rows"]:
            for a, ad in r["attacks"].items():
                rows.append(dict(target=r["target"], group=r["group"], source="attacks_alt",
                                 cell=cell, arm=arm, variant=a, p_emp=ad["p_emp"], z=np.nan,
                                 corrected=False))
            rows.append(dict(target=r["target"], group=r["group"], source="attacks_alt",
                             cell=cell, arm=arm, variant="p_combined", p_emp=r["p_combined"],
                             z=np.nan, corrected=True))
    df = pd.DataFrame(rows)
    df["corrected"] = df["corrected"].astype("boolean")    # 只对 attacks_alt 有意义
    df["detected"] = df["p_emp"] < 0.05
    return df


def self_check(det: pd.DataFrame) -> list[str]:
    key = ["target", "cell", "arm"]
    a = det[det.source == "membership_null"].set_index(key)["p_emp"]
    bad = []
    for src, var in (("mitigation_null", "released"), ("attacks_alt", "min_mean")):
        b = det[(det.source == src) & (det.variant == var)].set_index(key)["p_emp"]
        j = pd.concat([a.rename("a"), b.rename("b")], axis=1, join="inner")
        if len(j) != len(b):
            bad.append(f"{src}/{var}: {len(b) - len(j)} 行在 membership_null 里找不到")
        diff = j[(j.a - j.b).abs() > 1e-12]
        bad += [f"{src}/{var} {i}: membership {r.a} vs {r.b}" for i, r in diff.iterrows()]
        print(f"[pheno] {src}/{var} 对 membership_null 核对 {len(j)} 行,不一致 {len(diff)}",
              flush=True)
    return bad


def main() -> int:
    DEST.mkdir(parents=True, exist_ok=True)
    df, info = cohort_table()
    df.to_csv(DEST / "cohort506.csv", index_label="subject_id")
    print(f"[pheno] cohort506: {len(df)} 人,角色 {info['roles']};共识离群 "
          f"{info['n_consensus']},设计用 {info['n_design_outliers']},未入设计 "
          f"{info['consensus_not_in_design']}", flush=True)

    det = detection_long()
    bad = self_check(det)
    for b in bad:
        print(f"[pheno] MISMATCH {b}", flush=True)
    if bad:
        raise SystemExit(f"[pheno] {len(bad)} 处不一致,不写出")
    det.to_csv(DEST / "detection_long.csv", index=False)
    print(f"[pheno] detection_long: {len(det):,} 行", flush=True)

    t = df[df.role.isin(["outlier", "control"])].copy()
    ids = list(t.index)
    for cell in ("d1_c1", "d7_c1"):
        t = t.join(window_medians(cell, ids), how="left")
    # 连续量(p / z)与二值检出并存:分辨率 1/26,图里应画连续的那一列
    for src, cols, tag in (("membership_null", ["cell", "arm"], "mia"),
                           ("mechanism_null", ["cell", "variant"], "mech_dimts")):
        sub = det[det.source == src]
        for val in ("p_emp", "z", "detected"):
            w = sub.pivot_table(index="target", columns=cols, values=val, aggfunc="first")
            w.columns = [f"{tag}_{val}_{a}_{b}" for a, b in w.columns]
            t = t.join(w, how="left")
    t = t.sort_values(["role", "pair"], ascending=[False, True])
    t.to_csv(DEST / "targets26.csv", index_label="subject_id")
    (DEST / "meta.json").write_text(json.dumps(dict(
        screening=info, window_metric_columns=WIN_COLS,
        note="Window-level medians use real windows only. 'detected' = p_emp < 0.05 under "
             "the 25-draw cross-include null (resolution 1/26)."),
        indent=1, ensure_ascii=False, default=int))
    print(f"[pheno] targets26: {len(t)} 行 x {t.shape[1]} 列 -> {DEST}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
