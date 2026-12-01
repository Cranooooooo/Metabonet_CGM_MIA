#!/usr/bin/env python3
"""Export the CGM-FM background models for the Hugging Face Hub, check them, and optionally upload.

    python scripts/export_cgmfm_hf.py --zip Paper_5_MIA/ckpt/MIA_CGMFM.zip --out <dir> [--upload lcheng2/CGM-FM]

For each setting the final training checkpoint (iter-N.pt: model, EMA, optimizer and RNG state)
is reduced to what sampling needs: the EMA weights (safetensors) and a config.json with the
architecture, the sampler and the normalization constants that map model output back to
mmol/L. Before anything is written for upload, samples drawn from the exported weights are
compared with samples drawn from the original checkpoint under the same seed; they must match
exactly. Uploading needs a write token in $HF_TOKEN (or the default Hugging Face token file).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
MGDL = 18.0182
ARCH = {"hidden": 144, "n_enc_layers": 4, "n_dec_layers": 4, "n_heads": 8, "level_dims": 48}
SETTINGS = {  # setting -> (checkpoint inside the zip, cohort, steps, description)
    "d1_c1": ("MIA_CGMFM/cgm_fm_ckpts/igfm_priv_d1_c1/base/iter-25000.pt", "matrix_d1_c1", 25000,
              "one-day glucose (288 readings at 5 min)"),
    "d1_c2": ("MIA_CGMFM/cgm_fm_ckpts/igfm_priv_d1_c2/base/iter-25000.pt", "matrix_d1_c2", 25000,
              "one-day glucose and basal insulin per kg body weight (288 x 2)"),
    "d7_c1": ("MIA_CGMFM/cgm_fm_ckpts/igfm_priv_d7_c1/base/iter-12000.pt", "matrix_d7_c1", 12000,
              "seven-day glucose (2,016 readings at 5 min)"),
}


def build(T, C, state=None):
    from cgmoutlier.generators.igfm import IGFMGenerator
    g = IGFMGenerator(T=T, C=C, params={**ARCH, "sampling_steps": 500, "sample_batch": 64}, device="cpu")
    g._model = g._build()
    if state is not None:
        g._model.load_state_dict(state)
    g._fitted = True
    return g


def draw(g, n, seed):
    import torch
    torch.manual_seed(seed)
    return g.sample(n)


def export(zf, setting, out, check_n=4, check_steps=20):
    import torch
    from safetensors.torch import save_file
    member, cohort, steps, desc = SETTINGS[setting]
    man = json.loads((ROOT / "data/cohort" / cohort / "manifest.json").read_text())
    T, C = man["T"], man["C"]
    with zf.open(member) as f:
        ck = torch.load(f, map_location="cpu", weights_only=False)
    if ck.get("iter") != steps:
        raise SystemExit(f"{setting}: checkpoint is at iteration {ck.get('iter')}, expected {steps}")
    ema = {k[len("module."):]: v.contiguous() for k, v in ck["ema"].items() if k.startswith("module.")}
    # reference: the original checkpoint loaded the way training left it (EMA wrapper)
    ref = build(T, C, ck["model"])
    ref._ema = torch.optim.swa_utils.AveragedModel(ref._model)
    ref._ema.load_state_dict(ck["ema"])
    exp = build(T, C, ema)                                        # exported: plain network, EMA weights
    ref.params["sampling_steps"] = exp.params["sampling_steps"] = check_steps
    a, b = draw(ref, check_n, 7), draw(exp, check_n, 7)
    if not np.array_equal(a, b):
        raise SystemExit(f"{setting}: exported weights do not reproduce the checkpoint (max diff {np.abs(a - b).max()})")
    d = out / setting
    d.mkdir(parents=True, exist_ok=True)
    save_file(ema, str(d / "model.safetensors"))
    cfg = {
        "model": "CGM-FM", "setting": setting, "description": desc, "T": T, "C": C,
        "channels": [c["name"] for c in man["channel_constants"]],
        "architecture": ARCH, "parameters": int(sum(v.numel() for v in ema.values())),
        "training_steps": steps, "weights": "exponential moving average (decay 0.999)",
        "sampler": {"method": "Euler, unconditional, zero conditioning", "steps": 500, "from_t": 1.0, "to_t": 0.0},
        "normalization": {
            "zclip": man["zclip"],
            "channels": [{"name": c["name"], "mean": c["mean"], "sd": c["sd"],
                          "unit": "mg/dL" if c["name"] == "CGM" else "U/h per kg"} for c in man["channel_constants"]],
            "to_source_units": "value = x * zclip * sd + mean  (glucose in mg/dL; divide by 18.0182 for mmol/L)",
        },
        "training_data": {"source": "MetaboNet v1.1 (public; people with type 1 diabetes)",
                          "participants": 475, "windows": 5741,
                          "note": "background population only; none of the 26 audited targets"},
        "check": f"{check_n} samples at {check_steps} steps identical to the original checkpoint (seed 7)",
    }
    (d / "config.json").write_text(json.dumps(cfg, indent=2))
    print(f"[export] {setting}: {cfg['parameters'] / 1e6:.2f} M parameters, T={T} C={C}, iter {steps}; check passed", flush=True)
    return cfg


CARD = """---
license: cc-by-nc-4.0
tags:
- time-series
- synthetic-data
- continuous-glucose-monitoring
- diabetes
- flow-matching
- privacy
pipeline_tag: other
---

# CGM-FM: synthetic continuous glucose monitoring data

CGM-FM is a flow-matching generator for complete continuous glucose monitoring (CGM) windows, trained with an
auxiliary imputation task. These are the background models from the study *Privacy risks and glycaemic
fidelity of synthetic continuous glucose monitoring data*: generators trained on 475 participants with type 1
diabetes from the public MetaboNet v1.1 release, in three release settings.

| Folder | Setting | Window | Parameters | Training steps |
|---|---|---|---|---|
| `d1_c1/` | one-day glucose | 288 x 1 | {p_d1_c1} | 25,000 |
| `d1_c2/` | one-day glucose + basal insulin per kg | 288 x 2 | {p_d1_c2} | 25,000 |
| `d7_c1/` | seven-day glucose | 2,016 x 1 | {p_d7_c1} | 12,000 |

Each folder holds the exponential-moving-average weights (`model.safetensors`) and a `config.json` with the
architecture, the sampler and the normalization constants.

## Use

The network code is in the GitHub repository
[Cranooooooo/Metabonet_CGM_MIA](https://github.com/Cranooooooo/Metabonet_CGM_MIA) (branch `paper5-roc-analysis`).

```bash
git clone -b paper5-roc-analysis https://github.com/Cranooooooo/Metabonet_CGM_MIA.git && cd Metabonet_CGM_MIA
pip install -r requirements.txt && pip install -e . && pip install huggingface_hub safetensors
python demo/tools/sample_cgmfm.py --hf lcheng2/CGM-FM --setting d1_c1 --n 100 --mmol out.npy
```

`out.npy` then holds 100 synthetic one-day glucose traces in mmol/L, shape (100, 288, 1). Sampling integrates the
learned velocity field from Gaussian noise with 500 Euler steps; it runs on a CPU (about 3.5 s per one-day window on
16 cores) or much faster on a GPU. Without `--mmol` the output stays in the model's normalized units; convert with
`value = x * zclip * sd + mean` using the constants in `config.json`.

## Training data and settings

- Data: MetaboNet v1.1, 475 background participants (5,741 windows per setting) with at least 30 complete days.
  The 26 participants used as membership-audit targets and five excluded participants were not in the training set.
- Architecture: Transformer velocity network, 144-dimensional tokens, 4 encoder and 4 decoder layers, 8 heads;
  the first 48 bottleneck features are averaged over time. Training adds structured-masking imputation and
  two auxiliary losses on the bottleneck.
- Optimizer: AdamW, learning rate 5e-4, weight decay 1e-4, effective batch 256, gradient clipping 1.0,
  EMA decay 0.999.

## Privacy

The study audited CGM-FM with an include-one membership-inference design: for each of 26 targets, a generator
trained with that participant was compared with 25 trained with a different target. The original audited models
detected membership in 1, 3 and 3 of 26 targets in the three settings (ROC AUC 0.50, 0.62 and 0.55), against
14–20 for the strongest published comparator. The weights released here were trained again with the same data
and settings after the originals were lost; they are a fresh run of the audited procedure, not the audited
weights themselves, and low detection under one attack is not a formal privacy guarantee.

## Intended use and limitations

For research on synthetic CGM data, generative models of glucose dynamics and privacy auditing. Not for clinical
decision-making. The models reflect the MetaboNet participants (mainly automated-insulin-delivery studies) and
windows of at most seven days.

## Licence

CC BY-NC 4.0. The training data are subject to the MetaboNet terms of use.
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=ROOT / "Paper_5_MIA/ckpt/MIA_CGMFM.zip")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--upload", help="Hugging Face repo id, e.g. lcheng2/CGM-FM")
    a = ap.parse_args()
    with zipfile.ZipFile(a.zip) as zf:
        cfgs = {s: export(zf, s, a.out) for s in SETTINGS}
    fmt = lambda n: f"{n / 1e6:.2f} M"
    (a.out / "README.md").write_text(CARD.format(**{f"p_{s}": fmt(c["parameters"]) for s, c in cfgs.items()}))
    print(f"[export] wrote {a.out}")
    if a.upload:
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ.get("HF_TOKEN"))
        url = api.create_repo(a.upload, repo_type="model", private=False, exist_ok=True)
        api.upload_folder(folder_path=str(a.out), repo_id=a.upload, repo_type="model",
                          commit_message="CGM-FM background models (EMA weights, configs, model card)")
        print(f"[upload] {url}")


if __name__ == "__main__":
    main()
