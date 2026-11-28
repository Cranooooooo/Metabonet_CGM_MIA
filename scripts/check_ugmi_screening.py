"""uGMI 敏感性:只替换筛选里 A1/A4 用到的 GMI 列,其余 11 种方法用盘上保存的分数,重算 consensus。
uGMI 公式取自 Bergenstal et al. 2026 Diabetologia 正文(mmol/mol 形式,已核实)。"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, "src")
from cgmoutlier.data.cohort import load, channel_raw
from cgmoutlier.outliers import clinical as A
from cgmoutlier.outliers.run import consensus

OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
SEEDS = [2026, 7, 101, 999]
X, sids, man = load("data/cohort/matrix_detect")
g = channel_raw(X, man, "CGM")                       # mg/dL
mw = g.mean(1)
win = pd.DataFrame({"id": sids, "gmi": 3.31 + 0.02392 * mw, "ugmi": 1 / (0.07808 / (mw / 18.0182) + 0.003889) - 23.497, "mean": mw})
subj = win.groupby("id").mean()

summary = {}
for sd in SEEDS:
    src = Path(f"results/matrix/outliers/seed{sd}")
    C = pd.read_parquet(src / "_clinical.parquet")
    # 1) 复现检查:从 matrix_detect 算的 GMI/mean 与缓存一致;A1/A4 用原 GMI 与保存的分数一致
    dg = np.abs(C["gmi"] - subj.loc[C.index, "gmi"]).max()
    dm = np.abs(C["mean"] - subj.loc[C.index, "mean"]).max()
    a1 = pd.read_parquet(src / "A1.parquet").set_index("id")["score"].loc[C.index]
    a4 = pd.read_parquet(src / "A4.parquet").set_index("id")["score"].loc[C.index]
    r1 = np.abs(A.A1(C) - a1.to_numpy()).max(); r4 = np.abs(A.A4(C) - a4.to_numpy()).max()
    # 2) 换成 uGMI 重算 A1/A4,其余方法照搬
    Cu = C.copy(); Cu["gmi"] = subj.loc[C.index, "ugmi"].to_numpy()
    d = OUT / f"seed{sd}"; d.mkdir(exist_ok=True)
    for p in src.glob("[ABCDE]*.parquet"):
        pd.read_parquet(p).to_parquet(d / p.name)
    pd.DataFrame({"id": C.index, "score": A.A1(Cu)}).to_parquet(d / "A1.parquet")
    pd.DataFrame({"id": C.index, "score": A.A4(Cu)}).to_parquet(d / "A4.parquet")
    c_old = consensus(src, 5.0, 7); c_new = consensus(d, 5.0, 7)
    cut = c_old["cut_n"]
    top = lambda dd, m: set(pd.read_parquet(dd / f"{m}.parquet").nlargest(cut, "score")["id"])
    summary[sd] = dict(max_abs_gmi_diff=float(dg), max_abs_mean_diff=float(dm),
                       A1_reproduced=float(r1), A4_reproduced=float(r4),
                       A1_top25_changed=sorted(top(src, "A1") ^ top(d, "A1")),
                       A4_top25_changed=sorted(top(src, "A4") ^ top(d, "A4")),
                       consensus_same=c_old["outliers"] == c_new["outliers"],
                       consensus_set_same=set(c_old["outliers"]) == set(c_new["outliers"]),
                       old=c_old["outliers"], new=c_new["outliers"],
                       flagged_union_old=sorted(set().union(*[top(src, m) for m in c_old["candidates"]])),
                       flagged_union_new=sorted(set().union(*[top(d, m) for m in c_new["candidates"]])))
    s = summary[sd]
    print(sd, "repro gmi/mean/A1/A4:", f"{dg:.2e} {dm:.2e} {r1:.2e} {r4:.2e}",
          "| A1 top25 changed:", s["A1_top25_changed"], "| A4:", s["A4_top25_changed"],
          "| consensus same:", s["consensus_set_same"])

def stable(key):
    cnt = {}
    for sd in SEEDS:
        for i in summary[sd][key]: cnt[i] = cnt.get(i, 0) + 1
    return sorted(i for i, v in cnt.items() if v == 4), sorted(i for i, v in cnt.items() if v < 4)
ao, eo = stable("old"); an, en = stable("new")
uo = set().union(*[summary[s]["flagged_union_old"] for s in SEEDS]); un = set().union(*[summary[s]["flagged_union_new"] for s in SEEDS])
st = json.load(open("results/matrix/outliers/stability.json")); un_json = json.load(open("results/matrix/outliers/union_normals.json"))
print("atypical old (recomputed) =", len(ao), "excluded", len(eo), "| union", len(uo), "clean", 506 - len(uo))
print("atypical new (uGMI)       =", len(an), "excluded", len(en), "| union", len(un), "clean", 506 - len(un))
print("atypical identical:", ao == an, "| excluded identical:", eo == en, "| flagged union identical:", uo == un)
print("clean pool identical to union_normals.json under uGMI:", sorted(set(map(str, X.__class__ and [])) ) == [] and sorted(set(sids.tolist()) - un) == sorted(un_json["clean"]))
json.dump(dict(summary={str(k): v for k, v in summary.items()}, atypical_old=ao, atypical_new=an,
               excluded_old=eo, excluded_new=en), open(OUT / "ugmi_check.json", "w"), indent=1)
