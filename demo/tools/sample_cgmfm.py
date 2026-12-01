#!/usr/bin/env python3
"""Draw synthetic CGM windows from CGM-FM.

    # released weights from the Hugging Face Hub (EMA weights + config.json)
    python demo/tools/sample_cgmfm.py --hf lcheng2/CGM-FM --setting d1_c1 --n 100 --mmol out.npy
    # a local export folder (model.safetensors + config.json)
    python demo/tools/sample_cgmfm.py --dir path/to/d1_c1 --n 100 out.npy
    # a training checkpoint written by IGFMGenerator.fit (iter-N.pt)
    python demo/tools/sample_cgmfm.py --ckpt iter-25000.pt --T 288 --C 1 --n 100 out.npy

The sampler is the paper's: unconditional Euler integration from t = 1 to t = 0 with zero
conditioning, 500 steps, EMA weights. Output is (n, T, C) float32 in the model's normalized
units, or with --mmol glucose in mmol/L (and basal insulin in U/h per kg for two-channel models).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
ARCH = {"hidden": 144, "n_enc_layers": 4, "n_dec_layers": 4, "n_heads": 8, "level_dims": 48}
MGDL = 18.0182


def from_checkpoint(path, T, C):
    import torch
    from cgmoutlier.generators.igfm import IGFMGenerator
    g = IGFMGenerator(T=T, C=C, params=dict(ARCH), device="cpu")
    ck = torch.load(path, map_location="cpu", weights_only=False)
    g._model = g._build()
    g._model.load_state_dict(ck["model"])
    g._ema = torch.optim.swa_utils.AveragedModel(g._model)
    g._ema.load_state_dict(ck["ema"])
    g._fitted = True
    return g, None


def from_export(folder):
    from safetensors.torch import load_file
    from cgmoutlier.generators.igfm import IGFMGenerator
    cfg = json.loads((Path(folder) / "config.json").read_text())
    g = IGFMGenerator(T=cfg["T"], C=cfg["C"], params=dict(cfg["architecture"]), device="cpu")
    g._model = g._build()
    g._model.load_state_dict(load_file(str(Path(folder) / "model.safetensors")))
    g._fitted = True
    return g, cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--hf", help="Hugging Face repo id, e.g. lcheng2/CGM-FM (use with --setting)")
    src.add_argument("--dir", type=Path, help="local folder with model.safetensors and config.json")
    src.add_argument("--ckpt", type=Path, help="training checkpoint iter-N.pt (use with --T and --C)")
    ap.add_argument("--setting", default="d1_c1", choices=["d1_c1", "d1_c2", "d7_c1"])
    ap.add_argument("--T", type=int, default=288)
    ap.add_argument("--C", type=int, default=1)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--mmol", action="store_true", help="convert to mmol/L (needs config.json, i.e. --hf or --dir)")
    a = ap.parse_args()

    import torch
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    if a.hf:
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(a.hf, allow_patterns=[f"{a.setting}/*"])) / a.setting
        gen, cfg = from_export(folder)
    elif a.dir:
        gen, cfg = from_export(a.dir)
    else:
        gen, cfg = from_checkpoint(a.ckpt, a.T, a.C)
    gen.params.update({"sampling_steps": a.steps, "sample_batch": 64})
    n_par = sum(p.numel() for p in gen._model.parameters())
    print(f"[sample] {n_par / 1e6:.2f} M parameters, T={gen.T} C={gen.C}, {a.steps} Euler steps, n={a.n}", flush=True)
    t0 = time.time()
    x = gen.sample(a.n).astype(np.float64)
    if a.mmol:
        if cfg is None:
            raise SystemExit("--mmol needs config.json; use --hf or --dir")
        nz = cfg["normalization"]
        for i, c in enumerate(nz["channels"]):
            x[..., i] = x[..., i] * nz["zclip"] * c["sd"] + c["mean"]
            if c["name"] == "CGM":
                x[..., i] /= MGDL
    a.out.parent.mkdir(parents=True, exist_ok=True)
    np.save(a.out, x.astype(np.float32))
    print(f"[sample] wrote {a.out} {x.shape}, range [{x.min():.3f}, {x.max():.3f}]"
          f"{' (mmol/L)' if a.mmol else ''}, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
