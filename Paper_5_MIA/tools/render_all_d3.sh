#!/bin/sh
# Re-render every D3 manuscript figure (run tools/export_d3_data.py first if data changed).
set -e
cd "$(dirname "$0")/.."
R=tools/render_d3_figure.sh
$R figs/d3/fig1_design.html         figs/publication/fig1_design 692 250
$R figs/d3/fig2_audit.html          figs/publication/fig2_audit 692 435
$R figs/d3/fig3_clinical.html       figs/publication/fig3_clinical 692 416
$R figs/d3/fig4_patients.html       figs/publication/fig4_patients 692 416
$R figs/d3/fig5_representation.html figs/publication/fig5_representation 692 185
$R figs/d3/figS1_ks.html            figs/publication/figS1_clinical_configurations 692 405
$R figs/d3/figS2_joint.html         figs/publication/figS2_joint_phenotypes 692 431
$R figs/d3/fig_model_structure.html figs/publication/fig_model_structure 692 537
