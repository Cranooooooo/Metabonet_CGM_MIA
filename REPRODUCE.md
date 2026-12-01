# Reproducing *Privacy risks and glycaemic fidelity of synthetic continuous glucose monitoring data*

The manuscript lives in `Paper_5_MIA/`. This file says how every number in it was produced
and how to produce it again. There are three levels, from minutes on a laptop to the full
GPU campaign.

| Level | What you rerun | Needs | Time |
|---|---|---|---|
| 1 | Every table, figure and source-data file, from the results committed here | CPU, Python | minutes |
| 2 | The membership audit and clinical metrics, from released synthetic samples | CPU, the samples | hours |
| 3 | Everything, from the raw MetaboNet release: cohort, screening, all generators, audit | GPUs | thousands of GPU-hours |

## Environment

```bash
conda create -n cgmoutlier python=3.10 -y && conda activate cgmoutlier
pip install -r requirements.txt -r requirements-paper.txt && pip install -e .
export PYTHONNOUSERSITE=1          # a numpy in ~/.local breaks scikit-learn; see docs/PITFALLS.md
```

DiM-TS needs its own environment and a compiled Mamba kernel (`docs/DIMTS.md`). Level 1 does not.

## Level 1: regenerate the manuscript from committed results

```bash
make paper          # tables, figure data, source data, matplotlib figures, demo data
make paper-check    # the same, then fails unless every committed data file is regenerated (numbers to rtol 1e-9)
```

`make paper` runs, in order:

| Step | Script | Writes |
|---|---|---|
| ROC curves, AUCs, bootstrap bands, member ranks | `scripts/roc_rank.py` | `results/matrix/roc_rank.json`, `Paper_5_MIA/figs/publication/fig_roc.*`, `figs/source_data/fig_roc_*.csv` |
| DiM-TS training checkpoints | `scripts/dimts_steps_tradeoff.py` | `figs/publication/figS_dimts_steps.*`, `figs/source_data/figS_dimts_steps.csv` |
| Clinical summaries and Table 2 | `Paper_5_MIA/tools/build_publication_figures.py` | `figs/source_data/*.csv`, `sections/generated/clinical_table.tex` |
| Data for the D3 figures | `Paper_5_MIA/tools/export_d3_data.py`, `export_audit_data.py`, `export_temporal_audit_data.py` | `figs/d3/fig{2,3,4,5}_data.js`, `figS_data.js` |
| Interactive demo | `demo/build_data.py` | `demo/data/demo_data.js` |

The D3 figures (Figs. 1–3, 5, 6 and Supplementary Figs. S2–S4) are then drawn from those data files:
`Paper_5_MIA/tools/render_all_d3.sh` (Chrome) or, without Chrome,
`python3 Paper_5_MIA/tools/render_d3_firefox.py <page.html> <out> <width_px> <height_px>`
(sizes in `render_all_d3.sh`). The manuscript compiles with `pdflatex main && bibtex main && pdflatex main && pdflatex main`
in `Paper_5_MIA/`.

### Where each exhibit comes from

| Exhibit | Numbers | Produced by |
|---|---|---|
| Table 1 (fidelity and detection) | Context-FID | `results/matrix/quality_final/<cell>.json` (`scripts/eval_quality_tsgem.py`) |
| | Detections, AUC, *P* | `results/matrix/roc_rank.json` ← `membership_null.json`, `attacks_alt.json` |
| Table 2 (clinical characteristics) | window medians [IQR] | `build_publication_figures.py` ← `Paper_5_MIA/addon_data/extracted/results/clinical/windows/*.parquet` (`scripts/clinical_windows.py`) |
| Sequence-transformation table | DiM-TS detections | `results/matrix/mechanism_null.json` (`scripts/mechanism_null.py`) |
| Generator settings, metric definitions, screening methods | text | written by hand from `configs/`, `src/cgmoutlier/clinical/`, `src/cgmoutlier/outliers/` |
| Fig. 1 (design) | cohort counts | `figs/d3/fig1_data.js` (static, from `addon_data/extracted/results/phenotype/`) |
| Fig. 2 (audit, copy-paste control) | observed decisions | `export_audit_data.py` ← `membership_null.json` |
| Fig. 3 (CGM-FM architecture) | schematic | `figs/d3/fig_model_structure.html` |
| Fig. 4 (ROC) | curves and bands | `scripts/roc_rank.py` |
| Fig. 5 (clinical distributions) | KS, ECDFs | `export_d3_data.py` ← clinical window tables |
| Fig. 6 (participants) | profiles, *z*, *p* | `export_d3_data.py` ← `phenotype/targets26.csv` (`scripts/patient_phenotype.py`) |
| Supplementary Fig. S1 | Context-FID and per-participant AUC per checkpoint | `results/matrix/sweep/` (`scripts/subject_auc.py`) |
| Supplementary Figs. S2, S3 | KS and joint phenotypes for all settings | `export_d3_data.py` |
| uGMI robustness statement (Methods) | screening under uGMI | `scripts/check_ugmi_screening.py` → `results/matrix/outliers_ugmi/` |

## Level 2: rerun the audit from released samples

Given the synthetic releases of a setting (one `samples.npy` per model under
`results/runs/<campaign>/<job>/`), the audit and the clinical comparison are CPU-only:

```bash
python scripts/membership_null.py          # nearest-neighbour distances, ranks, p_t, z_t
python scripts/mechanism_null.py --cell d1_c1   # the six sequence transformations (one job per cell)
python scripts/mechanism_null.py --merge        # after all cells: merge and check against the frozen summary
python scripts/clinical_windows.py --cell d1_c1 # per-window clinical metrics
python scripts/eval_quality_tsgem.py --runs results/runs/<campaign>/base --cohort data/cohort/matrix_d1_c1 \
    --design results/matrix/design/rep1 --out <quality.json>
make paper
```

The releases used in the manuscript are no longer available (the run archive was deleted in
October 2026), so Level 2 currently needs Level 3 first. All derived results the manuscript
uses are committed, which is why Level 1 still reproduces every exhibit.

## Level 3: the full pipeline

The data are the public MetaboNet v1.1 release (people with type 1 diabetes). Raw data are not
redistributed here; `scripts/fetch_data.py` downloads them (`docs/DATA.md`). The derived one-day and
seven-day cohorts used by the paper are committed under `data/cohort/matrix_*`.

| Stage | What | Entry point |
|---|---|---|
| Cohort | 506 participants with ≥30 complete days in all three settings | `scripts/pbs/B1_matrix_prep.pbs` |
| Screening | 13 methods × 4 seeds, consensus ≥7 of 13 in every seed | `scripts/run_outliers.py`, `scripts/seed_stability.py`, `scripts/pbs/B4_rederive_consensus.pbs` |
| Design | 13 atypical targets, 13 window-count-matched controls, 475 background | `scripts/pbs/B5_final_design.pbs` → `results/matrix/design/rep1/` |
| CGM-FM | 1 background + 26 target-including models per setting | `scripts/run_loo.py --generator igfm` (below; `scripts/pbs/dev/igfm_priv_*.pbs`) |
| Comparators | DiM-TS, FourierDiffusion, DiffWave, Diffusion-TS, copy-paste | `scripts/pbs/B2_matrix_train.pbs`, `scripts/pbs/launch_matrix.sh`, `scripts/pbs/dev/bl_*.pbs`, `cp_*.pbs` |
| Quality | Context-FID and the other generation metrics | `scripts/pbs/D3_tsgem_allmodels.pbs` |
| Audit | membership statistic, ranks, transformations | `scripts/pbs/C1_analyse_d1_c1.pbs` (and `C2`, `C8`), `scripts/pbs/dev/mechanism_null.pbs` |
| Checkpoints | DiM-TS resampled at earlier checkpoints | `scripts/pbs/D10_steps_sweep.pbs`, `scripts/pbs/G2_d7_sweep.pbs` |

CGM-FM (code name `igfm`; the network is `vendor/IG-FM/igfm_core.py`) with the manuscript's settings,
one-day glucose background model (about 4.4 h on one A100, then about 15 min of sampling):

```bash
python -u scripts/run_loo.py --design results/matrix/design/rep1 --cohort data/cohort/matrix_d1_c1 \
  --out results/runs/igfm_priv_d1_c1 --generator igfm --job base --seed 2026 \
  --params '{"hidden":144,"level_dims":48,"order_dims":48,"steps":25000,"sampling_steps":500,
             "save_every":2000,"keep_checkpoints":2,"coord_mask":true,"p_block":0.35,"p_level":0.25,
             "iso_weight":false}'
```

Replace `--job base` by `--job include_<dataset>__<id>` for each of the 26 targets
(`results/matrix/design/rep1/jobs/`), and `matrix_d1_c1` by `matrix_d1_c2` or `matrix_d7_c1` for the
other settings (seven-day runs used 12,000 steps). Optimizer, batch, EMA and sampling settings are the
defaults in `src/cgmoutlier/generators/igfm.py` and are listed in the manuscript's generator-settings table.

## Released models

The CGM-FM background models of all three settings are on the Hugging Face Hub at
[lcheng2/CGM-FM](https://huggingface.co/lcheng2/CGM-FM) (EMA weights, configs, model card; CC BY-NC 4.0).
They were trained again with the commands above after the original run archive was lost, so they are a
fresh run of the audited procedure rather than the audited weights. To draw synthetic CGM:

```bash
pip install huggingface_hub safetensors
python demo/tools/sample_cgmfm.py --hf lcheng2/CGM-FM --setting d1_c1 --n 100 --mmol out.npy
```

`scripts/export_cgmfm_hf.py` builds the release from training checkpoints and checks that the exported weights
reproduce the checkpoint's samples exactly.

## What will not match exactly

- **Training randomness.** Every model was trained once. A retrained model gives a new release, so detections
  and AUCs will move within their bootstrap intervals rather than reproduce to the digit.
- **Context-FID scoring.** Re-scoring the same release in another job moves Context-FID by 1–5%, which is why all
  generators of a setting were scored together in one job.
- **Fonts.** Figures were drawn with Arial; machines without it fall back to the metric-compatible Liberation Sans.
- **NSCC specifics.** The `scripts/pbs/` files target the NSCC ASPIRE2A PBS cluster (`scripts/pbs/env.sh` sets the
  paths). On another machine, run the `python` lines inside them directly.

## Interactive demo

`demo/index.html` (open it in a browser) walks through the audit, the transformations, clinical fidelity and a
Turing test. See `demo/README.md`.
