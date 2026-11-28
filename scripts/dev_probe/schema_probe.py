import glob, json
import pandas as pd
for f in sorted(glob.glob("results/matrix/outliers/seed2026/*.parquet")) + ["data/cohort/matrix_d1_c1/subjects.parquet"]:
    d = pd.read_parquet(f)
    print("==", f, d.shape, "index:", d.index.name)
    print(d.dtypes.to_string()[:1500]); print(d.head(2).to_string()[:1200])
c = json.load(open("results/matrix/outliers/seed2026/consensus.json"))
des = json.load(open("results/matrix/design/rep1/design.json"))
print("consensus outliers", c["outliers"]); print("candidates", c.get("candidates"))
print("design outliers", des["outliers"]); print("votes sample", list(c["votes"].items())[:3] if isinstance(c["votes"], dict) else c["votes"][:3])
m = json.load(open("results/matrix/outliers/seed2026/meta.json")); print("meta", json.dumps(m)[:800])
import numpy as np
print("d1 days", np.load("data/cohort/matrix_d1_c1/days.npy", allow_pickle=True)[:3])
print("d7 day_start", np.load("data/cohort/matrix_d7_c1/day_start.npy", allow_pickle=True)[:3])
mn = json.load(open("results/matrix/mitigation_null.json")); k = "d1_c1/dimts"
print("mitnull keys", list(mn[k].keys()) if isinstance(mn[k], dict) else type(mn[k]))
