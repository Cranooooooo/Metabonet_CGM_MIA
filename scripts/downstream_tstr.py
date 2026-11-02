#!/usr/bin/env python
"""合成数据到底能不能用来【做事】—— train-on-synthetic, test-on-real。

npj Digital Medicine 这个 collection 明确要求 practical clinical applicability。论文
现在的效用证据有两类,都不是「能不能用」:
  * Context-FID / discriminative —— 嵌入空间的分布距离,不是任务;
  * 20 个血糖指标的分布比较 —— 是【边缘分布对不对】,不是【下游能不能学到东西】;
  * `predictive_score`(TSGEM 那个)是 GRU 一步预测 MAE,是个通用代理,不是临床终点。

这里补一个真正的临床下游任务,口径是标准的 TSTR:

    任务 A(分类) 用过去 2 小时预测未来 30 分钟内是否发生低血糖(< 70 mg/dL)
    任务 B(回归) 用过去 2 小时预测未来 30 分钟的平均血糖(mg/dL)

    训练集  合成:各生成器 base 那一份发布
            真实:非目标受试者的真实窗口  <- TRTR 上界
    测试集  26 个目标受试者的【真实】窗口

为什么测试集就是那 26 个人
--------------------------
对称设计里 base 训练时【排除了全部 26 个目标】。所以这 26 个人的真实记录对每一个
base 生成器都是没见过的数据 —— 不需要另外切分,就有一个干净的外部测试集,而且它对
所有 arm 完全相同。TRTR 那一支用的训练数据正是生成器见过的那 480 人,所以它是配平的
上界而不是一个更强的对手。

两个必须同时报的参照,否则数字读不出意义
----------------------------------------
1. **TRTR(真实训练)**。TSTR 的绝对值没有意义,有意义的是它和 TRTR 的差。
2. **persistence 基线**:分类用「当前血糖越低越危险」排序,回归直接用最后一个读数。
   一个在合成数据上训出来的模型如果打不过 persistence,那它没有学到任何时序结构,
   AUROC 再高也只是在复读当前血糖。

配平
----
每个 arm 的训练样本数【裁到同一个 cap】,否则比的是数据量不是数据质量。三个种子,
报 均值 ± 标准差。低血糖发生率逐 arm 打印 —— 一个从来不生成低血糖的发布,它的
分类器学不到东西,这一点要能从率上直接看出来,而不是从 AUROC 里猜。

    qsub -v CELL=d1_c1 scripts/pbs/dev/downstream_tstr.pbs
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from cgmoutlier._env import check as _envcheck                       # noqa: E402
_envcheck()
from cgmoutlier.data.cohort import load as load_cohort               # noqa: E402

ARMS = {
    "ours":         "results/runs/loo_igfm_priv_{cell}/base",
    "backbone":     "results/runs/loo_igfm_{cell}/base",
    "dimts":        "results/runs/matrix_{cell}/base",
    "copy_paste":   "results/runs/cp_matrix_{cell}/base",
    "diffwave":     "results/runs/bl_diffwave_{cell}/base",
    "fourierdiff":  "results/runs/bl_fourier_diff_{cell}/base",
    "diffusionts":  "results/runs/bl_diffusion_ts_{cell}/base",
}
CELLS = ("d1_c1", "d1_c2", "d7_c1")
DESIGN = Path("results/matrix/design/rep1")
HIST = 24           # 2 小时历史(5 分钟分辨率)
HORIZON = 6         # 预测未来 30 分钟
HYPO_MGDL = 70.0    # level-1 低血糖
SEEDS = (2026, 2027, 2028)


def _denorm_cgm(X, man):
    """通道 0(CGM)还原成 mg/dL。见 manifest 的 denorm_formula。"""
    cc = man["channel_constants"][0]
    if cc["name"] != "CGM":
        raise SystemExit(f"通道 0 是 {cc['name']!r},不是 CGM —— 标签会算错")
    return np.asarray(X)[:, :, 0] * man["zclip"] * cc["sd"] + cc["mean"]


def make_samples(W, man, stride, cap, rng):
    """(M,T,C) 的窗口 -> 监督样本 (x 归一化历史, y_hypo, y_mgdl, last_mgdl)。

    先按需要的条数裁窗口再展开,否则 d7(T=2016)乘以十几万条发布会直接吃光内存。
    """
    W = np.asarray(W)
    T, C = W.shape[1], W.shape[2]
    starts = np.arange(HIST, T - HORIZON + 1, stride)
    if len(starts) == 0:
        raise SystemExit(f"T={T} 放不下 HIST={HIST}+HORIZON={HORIZON}")
    need = int(np.ceil(cap / len(starts))) + 1
    if len(W) > need:
        W = W[np.sort(rng.choice(len(W), size=need, replace=False))]
    G = _denorm_cgm(W, man)                                   # (M,T) mg/dL
    xs, yh, yr, lastv = [], [], [], []
    for t in starts:
        xs.append(W[:, t - HIST:t, :])
        fut = G[:, t:t + HORIZON]
        yh.append(fut.min(1) < HYPO_MGDL)
        yr.append(fut.mean(1))
        lastv.append(G[:, t - 1])
    x = np.concatenate(xs).astype(np.float32)
    y = np.concatenate(yh).astype(np.float32)
    r = np.concatenate(yr).astype(np.float32)
    lv = np.concatenate(lastv).astype(np.float32)
    if len(x) > cap:
        k = np.sort(rng.choice(len(x), size=cap, replace=False))
        x, y, r, lv = x[k], y[k], r[k], lv[k]
    return x, y, r, lv


def _metrics(y, score, r, pred):
    from sklearn.metrics import roc_auc_score, average_precision_score
    out = {}
    if 0 < y.sum() < len(y):
        out["auroc"] = float(roc_auc_score(y, score))
        out["auprc"] = float(average_precision_score(y, score))
    else:
        out["auroc"] = None; out["auprc"] = None
    out["mae_mgdl"] = float(np.mean(np.abs(r - pred)))
    out["rmse_mgdl"] = float(np.sqrt(np.mean((r - pred) ** 2)))
    return out


def train_eval(xtr, ytr, rtr, xte, yte, rte, seed, epochs, batch, device):
    import torch
    import torch.nn as nn
    torch.manual_seed(seed)
    if device == "cuda":
        torch.cuda.manual_seed_all(seed)
    C = xtr.shape[2]
    # 回归目标标准化到【训练集】的尺度,再在评估时还原 —— 否则 mg/dL 量级会压掉分类头
    mu, sd = float(rtr.mean()), float(rtr.std() + 1e-6)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.gru = nn.GRU(C, 32, batch_first=True)
            self.cls = nn.Linear(32, 1)
            self.reg = nn.Linear(32, 1)

        def forward(self, x):
            h = self.gru(x)[0][:, -1]
            return self.cls(h).squeeze(-1), self.reg(h).squeeze(-1)

    dev = torch.device(device)
    net = Net().to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    bce, l1 = nn.BCEWithLogitsLoss(), nn.L1Loss()
    Xt = torch.from_numpy(xtr); Yt = torch.from_numpy(ytr)
    Rt = torch.from_numpy((rtr - mu) / sd)
    n = len(Xt)
    g = torch.Generator().manual_seed(seed)
    net.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=g)
        for i in range(0, n, batch):
            k = perm[i:i + batch]
            xb = Xt[k].to(dev, non_blocking=True)
            logit, val = net(xb)
            loss = bce(logit, Yt[k].to(dev)) + l1(val, Rt[k].to(dev))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
    net.eval()
    S, P = [], []
    with torch.no_grad():
        Xe = torch.from_numpy(xte)
        for i in range(0, len(Xe), 4096):
            lo, va = net(Xe[i:i + 4096].to(dev))
            S.append(lo.cpu().numpy()); P.append(va.cpu().numpy())
    score = np.concatenate(S)
    pred = np.concatenate(P) * sd + mu
    return _metrics(yte, score, rte, pred)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cell", choices=CELLS, required=True)
    ap.add_argument("--cap", type=int, default=200_000)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()

    import torch
    if a.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("[tstr] 要 cuda 但 torch.cuda.is_available() 为假 —— "
                         "退回 CPU 会慢到没意义,显式传 --device cpu 才允许")

    cell = a.cell
    X, sids, man = load_cohort(f"data/cohort/matrix_{cell}")
    sids = np.asarray([str(s) for s in sids])
    design = json.loads((DESIGN / "design.json").read_text())
    targets = {str(p["target"]) for p in design["pairs"]}
    if not targets <= set(sids):
        raise SystemExit(f"[tstr] {cell}: cohort 里缺目标 {sorted(targets - set(sids))[:5]}")
    is_t = np.isin(sids, list(targets))
    T = int(np.asarray(X).shape[1])
    stride = max(1, T // 48)          # d1(288)->6, d7(2016)->42:每个窗口约 44 个样本
    print(f"[tstr] {cell}: T={T} stride={stride} 目标 {is_t.sum()} 窗口 / "
          f"背景 {(~is_t).sum()} 窗口", flush=True)

    rng = np.random.default_rng(2026)
    xte, yte, rte, lte = make_samples(np.asarray(X)[is_t], man, stride,
                                      cap=10 ** 9, rng=rng)
    print(f"[tstr] 测试集(26 个目标的真实窗口): {len(xte):,} 样本, "
          f"低血糖率 {yte.mean()*100:.2f}%", flush=True)
    if not (0 < yte.sum() < len(yte)):
        raise SystemExit("[tstr] 测试集里低血糖全有或全无,AUROC 无定义")

    base = _metrics(yte, -lte, rte, lte)          # persistence:当前血糖越低越危险
    print(f"[tstr] persistence 基线  AUROC={base['auroc']:.4f} "
          f"AUPRC={base['auprc']:.4f} MAE={base['mae_mgdl']:.2f} mg/dL\n", flush=True)

    sources = {"real_background": np.asarray(X)[~is_t]}
    for arm, tmpl in ARMS.items():
        f = Path(tmpl.format(cell=cell)) / "samples.npy"
        if f.exists():
            sources[arm] = np.load(f, mmap_mode="r")
        else:
            print(f"[tstr] {arm}: 没有 {f},跳过", flush=True)

    out = {"cell": cell, "T": T, "stride": stride, "hist": HIST,
           "horizon": HORIZON, "hypo_mgdl": HYPO_MGDL, "cap": a.cap,
           "epochs": a.epochs, "seeds": list(SEEDS),
           "n_test": int(len(xte)), "test_hypo_rate": float(yte.mean()),
           "persistence": base, "arms": {}}

    for arm, W in sources.items():
        xtr, ytr, rtr, _ = make_samples(W, man, stride, a.cap,
                                        np.random.default_rng(2026))
        runs = [train_eval(xtr, ytr, rtr, xte, yte, rte, s, a.epochs,
                           a.batch, a.device) for s in SEEDS]
        agg = {}
        for k in runs[0]:
            v = [r[k] for r in runs if r[k] is not None]
            agg[k] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1))) \
                if len(v) == len(runs) else None
        out["arms"][arm] = dict(n_train=int(len(xtr)),
                                train_hypo_rate=float(ytr.mean()),
                                per_seed=runs, agg=agg)
        print(f"[tstr] {arm:16s} n={len(xtr):>7,d} 训练集低血糖率 "
              f"{ytr.mean()*100:5.2f}%  "
              f"AUROC {agg['auroc']['mean']:.4f}±{agg['auroc']['sd']:.4f}  "
              f"AUPRC {agg['auprc']['mean']:.4f}±{agg['auprc']['sd']:.4f}  "
              f"MAE {agg['mae_mgdl']['mean']:.2f}±{agg['mae_mgdl']['sd']:.2f}",
              flush=True)

    dest = Path(f"results/clinical/downstream_tstr_{cell}.json")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(out, indent=1))
    print(f"\n[tstr] 写出 {dest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
