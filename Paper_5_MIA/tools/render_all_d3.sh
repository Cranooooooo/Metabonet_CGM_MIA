#!/bin/sh
# Re-render every D3 manuscript figure (run tools/export_d3_data.py first if data changed).
set -e
cd "$(dirname "$0")/.."
R=tools/render_d3_figure.sh
$R figs/d3/fig1_design.html         figs/publication/fig1_design 494 359
$R figs/d3/fig2_audit.html          figs/publication/fig2_audit 494 367
$R figs/d3/fig3_clinical.html       figs/publication/fig3_clinical 494 365
$R figs/d3/fig4_patients.html       figs/publication/fig4_patients 494 424
$R figs/d3/fig5_representation.html figs/publication/fig5_representation 297 118
$R figs/d3/figS1_ks.html            figs/publication/figS1_clinical_configurations 494 341
$R figs/d3/figS2_joint.html         figs/publication/figS2_joint_phenotypes 494 359
$R figs/d3/fig_model_structure.html figs/publication/fig_model_structure 494 512
