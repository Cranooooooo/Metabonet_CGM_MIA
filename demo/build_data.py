#!/usr/bin/env python3
"""Bake demo/data/demo_data.js from results already in this repository.

    python demo/build_data.py            # run from the repository root

Nothing here is re-estimated. Every number shown by the demo is read from a committed
results file and checked against the value printed in the manuscript:

  results/matrix/roc_rank.json                         ROC curves, bands, AUCs, member ranks
  Paper_5_MIA/figs/d3/fig4_data.js                     participant profiles, z_t, p_t (Fig. 6)
  Paper_5_MIA/figs/d3/fig3_data.js, figS_data.js       KS distances and distributions (Fig. 5, S2)
  Paper_5_MIA/addon_data/extracted/results/phenotype/{cohort506,targets26}.csv
                                                       roles; DiM-TS detections after each transformation
  data/cohort/matrix_d1_c1/cohort.npz                  real one-day windows (Turing test, examples)

The Turing test needs a pool of synthetic windows. The weights of the models in the paper
are no longer available, so until a model is retrained (scripts/pbs/*) the synthetic pool
is a PLACEHOLDER: a simple stochastic glucose model, written here, that no reader should
mistake for CGM-FM. The payload carries `turing.placeholder = true` and the page shows a
banner whenever it is set. Replace it with real samples via --synthetic path/to/samples.npy
(an (N, 288) or (N, 288, 1) array in mmol/L or in the model's normalized units).
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "demo" / "data" / "demo_data.js"
MGDL = 18.0182
CELLS = ["d1_c1", "d1_c2", "d7_c1"]
CELL_NAMES = {"d1_c1": "1-day glucose", "d1_c2": "1-day glucose + basal", "d7_c1": "7-day glucose"}
ARMS = ["ours", "dimts", "fourierdiff", "diffwave", "diffusionts", "copy_paste"]
ARM_NAMES = {"ours": "CGM-FM", "dimts": "DiM-TS", "fourierdiff": "FourierDiffusion",
             "diffwave": "DiffWave", "diffusionts": "Diffusion-TS", "copy_paste": "Copy-paste control"}
# Detections printed in Table 1 / Table 4 of the manuscript; the build fails if the data disagree.
TABLE1_DET = {("d1_c1", "ours"): 1, ("d1_c2", "ours"): 3, ("d7_c1", "ours"): 3,
              ("d1_c1", "dimts"): 18, ("d1_c2", "dimts"): 14, ("d7_c1", "dimts"): 20}
TRANSFORMS = [  # key in cohort506.csv, label, what it removes
    ("untouched", "Original sequence", "Nothing"),
    ("hourly", "Hourly averaging", "Detail finer than one hour"),
    ("level", "Mean removal", "Each window's overall glucose level"),
    ("zscore", "Within-window standardization", "Level and amplitude"),
    ("diff", "Adjacent differences", "Absolute level (keeps the sequence of changes)"),
    ("sorted", "Temporal-order removal", "Temporal order (keeps every value)"),
    ("diff+sorted", "Differences + order removal", "Level and order (keeps only the distribution of changes)"),
]
TABLE4_DET = {"untouched": (18, 14, 20), "hourly": (19, 16, 20), "level": (18, 17, 18), "zscore": (16, 12, 18),
              "diff": (17, 8, 12), "sorted": (8, 8, 7), "diff+sorted": (0, 2, 0)}


def read_js_const(path: Path, name: str):
    txt = path.read_text()
    m = re.search(rf"^const {name} = (.*?);\s*$", txt, re.M | re.S)
    if not m:
        raise SystemExit(f"{name} not found in {path}")
    return json.loads(m.group(1))


def r(x, nd=4):
    return None if x is None else round(float(x), nd)


def audit_block():
    roc = json.loads((ROOT / "results/matrix/roc_rank.json").read_text())
    copy = read_js_const(ROOT / "Paper_5_MIA/figs/d3/fig2_data.js", "COPY_PASTE")
    label = {p["target"]: p["id"] for p in copy["d1_c1"]}          # Loop/1142 -> A01
    out = {}
    for cell in CELLS:
        for arm in ARMS:
            s = roc["cells"].get(f"{cell}/{arm}")
            if s is None:
                continue
            if (cell, arm) in TABLE1_DET and s["n_rank1"] != TABLE1_DET[(cell, arm)]:
                raise SystemExit(f"{cell}/{arm}: {s['n_rank1']} detections, Table 1 says {TABLE1_DET[(cell, arm)]}")
            ranks = {label[k]: int(v) for k, v in s["ranks"].items()}
            if len(ranks) != 26:
                raise SystemExit(f"{cell}/{arm}: {len(ranks)} ranks")
            band = s.get("band")
            out[f"{cell}/{arm}"] = {
                "auc": r(s["auc"], 3), "auc_lo": r(s["auc_lo"], 3), "auc_hi": r(s["auc_hi"], 3),
                "p": r(s["p_uniform_ranks"]), "n_det": s["n_rank1"],
                "fpr": [r(v) for v in s["fpr"]], "tpr": [r(v) for v in s["tpr"]],
                "band": None if not band else {k: [r(v) for v in band[k][::4]] for k in ("fpr", "tpr_lo", "tpr_hi")},
                "ranks": ranks,
            }
    return out


def participants_block():
    feats = read_js_const(ROOT / "Paper_5_MIA/figs/d3/fig4_data.js", "FEATURES")
    pats = read_js_const(ROOT / "Paper_5_MIA/figs/d3/fig4_data.js", "PATIENTS")
    keep = []
    for p in pats:
        keep.append({"id": p["id"], "group": p["group"], "study": p["study"], "pheno": p["pheno"],
                     "z": {k: r(v, 2) for k, v in p["z"].items()}, "p": {k: r(v) for k, v in p["p"].items()}})
    return feats, keep


def transforms_block():
    ph = ROOT / "Paper_5_MIA/addon_data/extracted/results/phenotype"
    rows = list(csv.DictReader(open(ph / "cohort506.csv")))
    targets = list(csv.DictReader(open(ph / "targets26.csv")))
    if len(targets) != 26:
        raise SystemExit(f"{len(targets)} targets in cohort506.csv")
    out = []
    for key, name, removes in TRANSFORMS:
        counts = [sum(x[f"mech_dimts_detected_{c}_{key}"] == "True" for x in targets) for c in CELLS]
        if tuple(counts) != TABLE4_DET[key]:
            raise SystemExit(f"{key}: {counts}, Table 4 says {TABLE4_DET[key]}")
        out.append({"key": key, "name": name, "removes": removes, "det": counts})
    roles = {x["subject_id"]: x["role"] for x in rows}
    return out, roles


def real_windows():
    z = np.load(ROOT / "data/cohort/matrix_d1_c1/cohort.npz", allow_pickle=True)
    man = json.loads((ROOT / "data/cohort/matrix_d1_c1/manifest.json").read_text())
    cc = man["channel_constants"][0]
    g = z["windows"][:, :, 0].astype(np.float64) * man["zclip"] * cc["sd"] + cc["mean"]     # mg/dL
    return g / MGDL, z["subject_ids"]


def placeholder_pool(n, seed=20261128):
    """Stochastic stand-in, NOT a generator from the paper: AR(1) drift + three meal bumps."""
    rng = np.random.default_rng(seed)
    t = np.arange(288)
    out = []
    for _ in range(n):
        base = rng.uniform(6.0, 10.5)
        ar = np.zeros(288)
        for i in range(1, 288):
            ar[i] = 0.985 * ar[i - 1] + rng.normal(0, 0.12)
        v = base + 0.8 * np.sin(2 * np.pi * t / 288 - rng.uniform(0, 2 * np.pi)) + ar
        for h in (7.5, 12.5, 19.0):
            c = (h + rng.normal(0, 0.8)) * 12
            dt = (t - c) / 12
            v += np.where(dt > 0, rng.uniform(1.5, 4.5) * dt * np.exp(1 - dt / 0.9) / 0.9 * 0.35, 0)
        out.append(np.clip(v, 2.2, 22.2))
    return np.array(out)


def features(a):
    """(N, 288) mmol/L -> six clinical features used by the machine baseline."""
    d = np.diff(a, axis=1)
    return np.column_stack([a.mean(1), a.std(1), ((a >= 3.9) & (a < 10.0)).mean(1),
                            np.abs(d).max(1), np.abs(d).mean(1), (a[:, 12:] - a[:, :-12]).std(1)])


def nn_baseline(real, syn):
    """Leave-one-out 1-NN two-sample test on standardized features: accuracy of telling the pools apart."""
    X = np.vstack([features(real), features(syn)])
    y = np.r_[np.zeros(len(real)), np.ones(len(syn))]
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    D = ((X[:, None] - X[None]) ** 2).sum(-1)
    np.fill_diagonal(D, np.inf)
    return float((y[D.argmin(1)] == y).mean())


def turing_block(synthetic: Path | None, roles, kind="placeholder", label=None, norm=None, n_pool=60, seed=2026):
    """kind: 'placeholder' (stand-in model), 'legacy' (an earlier model/cohort) or 'paper'.
    norm: (mean_mgdl, sd_mgdl, zclip) of the cohort the samples were normalized with; default = paper cohort."""
    g, sids = real_windows()
    rng = np.random.default_rng(seed)
    bg = np.array([roles.get(s) == "background" for s in sids])        # never show audit targets
    idx = rng.choice(np.flatnonzero(bg), n_pool, replace=False)
    real = g[idx]
    if synthetic is None:
        syn, kind = placeholder_pool(n_pool), "placeholder"
        label = "placeholder stochastic model (demo/build_data.py)"
    else:
        a = np.load(synthetic, mmap_mode="r")                           # large arrays: read only the rows used
        pick = np.sort(rng.choice(len(a), min(n_pool, len(a)), replace=False))
        a = np.asarray(a[pick], dtype=np.float64)
        a = a[..., 0] if a.ndim == 3 else a
        if a.shape[1] != 288:
            raise SystemExit(f"expected one-day windows of 288 readings, got {a.shape}")
        if np.nanmax(np.abs(a)) <= 1.5:                                   # normalized units -> mmol/L
            if norm is None:
                man = json.loads((ROOT / "data/cohort/matrix_d1_c1/manifest.json").read_text())
                norm = (man["channel_constants"][0]["mean"], man["channel_constants"][0]["sd"], man["zclip"])
            mean, sd, zc = norm
            a = (a * zc * sd + mean) / MGDL
        syn = np.clip(a, 2.2, 22.2)                                       # the sensor's reporting range
        label = label or str(synthetic)
    q = lambda arr: [[round(float(v), 1) for v in row] for row in arr]
    return {"placeholder": kind == "placeholder", "kind": kind, "source": label, "units": "mmol/L", "T": 288,
            "minutes": 5, "real": q(real), "synthetic": q(syn), "machine_accuracy": round(nn_baseline(real, syn), 3),
            "machine_method": "leave-one-out 1-NN two-sample test on six clinical features "
                              "(mean, SD, TIR, peak and mean |change|, CONGA-1)"}


def example_window(roles):
    g, sids = real_windows()
    bg = np.flatnonzero([roles.get(s) == "background" for s in sids])
    tir = ((g[bg] >= 3.9) & (g[bg] < 10.0)).mean(1)
    i = bg[np.argsort(np.abs(tir - np.median(tir)))[0]]                  # a typical day
    return [round(float(v), 2) for v in g[i]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synthetic", type=Path, help="samples.npy for the Turing test (default: placeholder)")
    ap.add_argument("--kind", choices=["legacy", "paper"], default="paper",
                    help="legacy = samples from an earlier model/cohort, not the paper's models")
    ap.add_argument("--label", help="how the page names the synthetic source")
    ap.add_argument("--norm", nargs=3, type=float, metavar=("MEAN_MGDL", "SD_MGDL", "ZCLIP"),
                    help="normalization constants of the cohort the samples come from (default: paper cohort)")
    args = ap.parse_args()
    feats, pats = participants_block()
    trans, roles = transforms_block()
    ks_all = read_js_const(ROOT / "Paper_5_MIA/figs/d3/figS_data.js", "KS")
    payload = {
        "cells": CELLS, "cell_names": CELL_NAMES, "arms": ARMS, "arm_names": ARM_NAMES,
        "audit": audit_block(), "features": feats, "participants": pats, "transforms": trans,
        "ks": ks_all, "dist": read_js_const(ROOT / "Paper_5_MIA/figs/d3/fig3_data.js", "DIST"),
        "example": example_window(roles),
        "turing": turing_block(args.synthetic, roles, args.kind, args.label, args.norm),
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("/* Generated by demo/build_data.py from committed results -- do not edit. */\n"
                   "window.DEMO = " + json.dumps(payload, separators=(",", ":")) + ";\n")
    t = payload["turing"]
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1e6:.2f} MB); turing source={t['kind']}, "
          f"machine accuracy {t['machine_accuracy']:.2f}")


if __name__ == "__main__":
    main()
