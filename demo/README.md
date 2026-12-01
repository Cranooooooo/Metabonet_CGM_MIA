# Interactive demo: membership audit of synthetic CGM

A single static page (HTML + JavaScript + D3 v7, no build step) that walks through the study
*Privacy risks and glycaemic fidelity of synthetic continuous glucose monitoring data*.

| Section | What it shows | Data |
|---|---|---|
| 1. How the audit works | Draw a target, see which of the 26 generators included it and where its member release ranked | `results/matrix/roc_rank.json` |
| 2. Audit explorer | ROC curve (with bootstrap band) and member ranks for every setting and generator; click a target for its glucose profile and detections | `roc_rank.json`, Fig. 6 data |
| 3. Where DiM-TS leaks | Apply each sequence transformation to a real day and see DiM-TS detections afterwards | Table 4 detections |
| 4. Clinical fidelity | KS distances for 20 CGM metrics; cumulative distributions of MAG and TIR | Fig. 5 / Supplementary Fig. S2 data |
| 5. Turing test | Two one-day traces, pick the real one; accuracy with a Wilson interval, exact binomial P, position bias and a 1-NN machine baseline | real background days from `data/cohort/matrix_d1_c1` + a synthetic pool |

Sections 1–4 use only results committed to this repository, and `build_data.py` checks every count
against the tables in the manuscript before writing the data file.

## Run it

Open `demo/index.html` in a browser. Nothing needs to be installed or served; the data are in
`demo/data/demo_data.js`.

## Rebuild the data

```bash
python demo/build_data.py                                   # placeholder synthetic pool
python demo/build_data.py --synthetic samples.npy           # a trained model's one-day samples
```

On the NSCC cluster run it as a job, not on the login node: `qsub -o logs/demo_build.pbs.log demo/build_demo.pbs`.

## About the Turing-test pool

The weights and samples of the models evaluated in the paper are no longer available. The page
therefore states which pool it is showing:

- **placeholder**: a simple stochastic glucose model written to test the page;
- **legacy** (`build_demo.pbs`): the base release of an earlier DiM-TS model trained on
  a previous 875-participant MetaboNet cohort. It shows what DiM-TS-style samples look like, but it is not
  the audited model;
- **paper** (current): 300 one-day windows from the CGM-FM model released at
  [lcheng2/CGM-FM](https://huggingface.co/lcheng2/CGM-FM), trained again with the paper's data and settings
  (`demo/sample_cgmfm.pbs`, or `python demo/tools/sample_cgmfm.py --hf lcheng2/CGM-FM --setting d1_c1 --n 300 out.npy`).
  On six clinical features a 1-NN two-sample test tells these apart from real days 46% of the time, i.e. at chance.

Real days are drawn only from background participants, never from the 26 audit targets.
`demo/tools/check_page.py` opens the page in headless Firefox, reports script errors and saves a
screenshot of each section.
