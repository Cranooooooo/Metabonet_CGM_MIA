from pathlib import Path
import json
import pandas as pd
R=Path(__file__).resolve().parents[1];D=R/'addon_data/extracted/results'
S=pd.read_csv(R/'figs/source_data/clinical_summary.csv')
M=pd.read_csv(R/'figs/source_data/metric_dictionary.csv');M=M.drop_duplicates('name')
ref=pd.read_csv(R/'figs/source_data/reference_sensitivity.csv')
core=json.loads((R/'figs/source_data/build_summary.json').read_text())['core20']
extras=['uGMI %','中位血糖','Lability Index','AARC','CONGA-2','CONGA-4','PGS(近似)','GRI','BGRI','%T70-140','%T70-160','%T50-140','%GRADEhypo']
name={'平均血糖':'Mean glucose','中位血糖':'Median glucose','PGS(近似)':'PGS approximation'}
def esc(x):return str(x).replace('&',r'\&').replace('%',r'\%').replace('_',r'\_').replace('>=',r'$\geq$').replace('<',r'$<$').replace('>',r'$>$')
def label(x):return esc(name.get(x,x))
p=[r'''\documentclass[10pt]{article}
\usepackage[a4paper,margin=17mm]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{graphicx,booktabs,longtable,array,amsmath,caption}
\usepackage[hidelinks]{hyperref}
\captionsetup{font=small,labelfont=bf}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\setlength{\parindent}{0pt}
\setlength{\parskip}{5pt}
\begin{document}
\begin{center}\Large\textbf{Supplementary Information}\\[6pt]
\normalsize Privacy risks and glycaemic fidelity of synthetic continuous glucose monitoring data
\end{center}

\section*{Clinical evaluation population and metric scope}
The primary clinical reference consists of 5,741 real windows from the 475 background participants, compared with 5,741 synthetic windows from each of the background releases of CGM-FM, DiM-TS and the copy-paste control. The same set sizes apply in all three configurations. All 6,072 real windows from 506 participants are retained as a sensitivity reference. This is a comparison to the training population, not evidence of generalization to an independent clinical cohort. Each model contributes one background release; repeated windows are not independent patients.

The fixed one-day core contains 20 outputs. Thirteen additional metrics bring the complete one-day battery to 33; seven-day windows additionally include MODD and ADRR, giving 35 battery outputs. Event, position-based and hourly summaries are separate derived outputs and are not counted as members of the core battery. The core follows the fixed output list of the metric implementation rather than observed model fit. Glucose values and clinical thresholds below are in mmol/L.

\begin{table}[ht]
\centering\small
\caption{Source-dataset composition of the target and background populations.}
\begin{tabular}{lrrrr}\toprule
Dataset & Atypical & Control & Background & Excluded \\\midrule
''']
meta=json.loads((D/'phenotype/meta.json').read_text())['screening']['study_by_role']
for study in ['Loop','DCLP3','DCLP5','HUPA-UCM','PEDAP']:
 p.append(study+' & '+' & '.join(str(meta[g][study]) for g in ['outlier','control','background','excluded'])+r' \\')
p.append(r'''\midrule Total & 13 & 13 & 475 & 5 \\\bottomrule\end{tabular}
\end{table}
The five excluded participants were selected as consensus outliers under one to three of four screening seeds. The controls came from a pool of 390 participants never flagged by any screening method under any seed. Controls are therefore selected typical participants, not a random population sample. Source dataset differs between the groups; no fairness or independent physiological-risk association is inferred.
\clearpage
\begin{figure}[p]\centering
\includegraphics[width=\linewidth]{figs/publication/figS1_clinical_configurations.pdf}
\caption{Distribution agreement across release configurations. KS distances to the real background-window distribution for all 20 core CGM metrics. Panels a--c correspond to one-day CGM, one-day CGM with basal insulin and seven-day CGM. Each comparison uses 5,741 real windows and 5,741 synthetic windows; the real population comprises 475 participants. Colour limits are shared across panels. All windows are retained, with no confidence intervals or tests inferred from these descriptive distances. Copy denotes the copy-paste positive control. Additional seven-day metrics and the 13 supplementary battery metrics are reported in source data.}
\end{figure}
\clearpage
\begin{figure}[p]\centering
\includegraphics[width=\linewidth]{figs/publication/figS2_joint_phenotypes.pdf}
\caption{Joint CGM phenotypes across configurations. Top row: mean glucose and CV. Bottom row: TIR and TBR below 3.9 mmol/L. Columns correspond to one-day CGM, one-day CGM with basal insulin and seven-day CGM. Every point is a window (5,741 per real or synthetic set); marks are rendered with transparency without subsampling. Lines connect medians within up to eight equal-frequency bins of the horizontal variable, calculated separately for each set; tied bin boundaries are merged. Real/synthetic windows are not patient-paired. Lines and rank correlations in source data are descriptive and not causal or inferential associations.}
\end{figure}
\clearpage
\section*{Metric definitions and interpretation}
MAG is the mean absolute glucose change per elapsed hour, not the mean amplitude of glycaemic excursions (MAGE). These quantities have different units and describe different aspects of the trajectory. All reported clinical summaries were computed from the per-window outputs of the evaluated background releases.

\begin{longtable}{@{}p{0.19\linewidth}p{\dimexpr0.81\linewidth-2\tabcolsep\relax}@{}}
\caption{Core metric battery and operational interpretation.}\\
\toprule Metric & Definition or implementation note \\\midrule\endfirsthead
\toprule Metric & Definition or implementation note \\\midrule\endhead
''')
defs={
'MAG':r'Sum of absolute adjacent glucose differences divided by elapsed hours; reported in mmol/L/h.',
'GVP %':r'Percentage excess of glucose-trajectory path length over a flat trace, calculated with five-minute time spacing and glucose differences multiplied by 18.0182, as in the original definition. It is not CV.',
'J-index':r'$0.3247(\mu+SD)^2$, with glucose moments in mmol/L.',
'CONGA-1':r'Sample SD of one-hour glucose differences; mmol/L.',
'SD':r'Within-window sample standard deviation of glucose; mmol/L.',
'MAGE':r'Mean amplitude of adjacent raw turning-point excursions exceeding one within-window sample SD, including rises and falls; mmol/L. Implementation-dependent; no claim of equivalence to other MAGE algorithms.',
'CV %':r'$100 SD/\mu$, with both moments from the same window.',
'%T<54':r'Percentage of readings strictly below 3.0 mmol/L; includes all below-threshold readings, whether or not an event qualifies.',
'LBGI':r'Mean low-side risk after the Kovatchev transformation. Glucose is clipped to 1.1--33.3 mmol/L for this transformation.',
'%T<70':r'Percentage of readings strictly below 3.9 mmol/L. This includes the below-3.0 subset; the two percentages must not be added.',
'M-value':r'Mean of $|10\log_{10}(G/5.550)|^3$, using glucose in mmol/L.',
'IGC':r'Sum of high and low glucose indices, with thresholds 7.8 and 4.4 mmol/L, exponents 1.1 and 2, and divisor 30, applied to glucose differences multiplied by 18.0182 as in the original definition.',
'GRADE':r'Within-window median of the implemented GRADE risk transform (glucose converted to mmol/L; transformed risk clipped to 0--50).',
'%T70-180':r'Percentage of readings with $3.9\leq G<10.0$ mmol/L. The upper boundary is excluded in this implementation.',
'HBGI':r'Mean high-side risk after the Kovatchev transformation, with the same glucose clipping as LBGI.',
'%T>180':r'Implemented as percentage of readings with $G\geq10.0$ mmol/L, despite the legacy field name.',
'%T>140':r'Implemented as percentage of readings with $G\geq7.8$ mmol/L.',
'%GRADEhyper':r'Percentage of total GRADE risk contributed by glucose values above 7.8 mmol/L, not the percentage of time above that threshold.',
'平均血糖':r'Within-window mean glucose; mmol/L.',
'%T>250':r'Implemented as percentage of readings with $G\geq13.9$ mmol/L.'}
for m in core:p.append(label(m)+' & '+defs[m]+r' \\')
p.append(r'''\bottomrule\end{longtable}

The 13 supplementary metrics are uGMI, median glucose, the implemented lability index, AARC, CONGA-2, CONGA-4, an approximate PGS, GRI, BGRI, time in 3.9--7.8, 3.9--8.9 and 2.8--7.8 mmol/L, and the hypoglycaemic GRADE fraction. AARC is MAG/60 when expressed in mmol/L/min and is not independent evidence. The lability index here is the mean squared one-hour glucose difference, not a per-week-normalized clinical lability index. PGS is explicitly an approximation. GMI from short windows is retained only as a computational summary, not as a substitute for measured HbA1c or long-term clinical control. MODD is the mean absolute difference between observations 24 hours apart; ADRR is the mean over days of the maximum low-side plus maximum high-side glucose-risk score.

\section*{Event structure and temporal interpretation}
For events below 3.9 or 3.0 mmol/L, three consecutive below-threshold readings are required. An event ends after three consecutive readings at or above that same threshold; shorter recoveries are included within its span. Observed duration extends from the first to the last below-threshold sample, inclusive of the five-minute sampling interval. Boundary-touching events are retained, so durations and counts are window-limited. The 3.0-mmol/L implementation uses a threshold-specific recovery rule and should not be equated with definitions requiring recovery above 3.9 mmol/L for every event. Event duration therefore need not equal TBR times total recording time. Event counts at the two thresholds are nested and must not be summed. Results describe glucose-defined events, not clinically adjudicated severe hypoglycaemia.

The main manuscript uses event summaries from one-day windows. Comparisons across one- and seven-day windows would require exposure normalization and consideration of different boundary-censoring effects. No clinical nighttime interpretation is made because the local-time status of source timestamps is not established. Hourly summaries describe positions in aligned windows, not independently verified circadian physiology.

\section*{Sensitivity to the real reference population}
The primary reference excludes the 26 targets and five unstable outliers because they were absent from the background generators' training sets. The sensitivity analysis retains all 506 participants (6,072 windows). The table below gives the largest absolute change in KS distance among the 20 core metrics when substituting the full-cohort reference. It is descriptive and does not assess external generalization.
\begin{table}[ht]\centering\small
\caption{Largest core-metric KS change when using all 506 participants as the real reference.}
\begin{tabular}{lrrr}\toprule Configuration & CGM-FM & DiM-TS & Copy-paste \\\midrule
''')
for c,title in zip(['d1_c1','d1_c2','d7_c1'],['1-day CGM','1-day CGM + basal','7-day CGM']):
 vals=[]
 for s in ['ours','dimts','copy_paste']:
  v=ref[(ref.cell==c)&(ref['set']==s)&ref.metric.isin(core)];vals.append(f'{(v.ks_background-v.ks_full_cohort).abs().max():.4f}')
 p.append(title+' & '+' & '.join(vals)+r' \\')
p.append(r'''\bottomrule\end{tabular}\end{table}

\section*{Source data and scope}
Source tables provide per-metric sample size, missing-value count, mean, SD, median, quartiles, zero proportion, KS distance and Wasserstein distance for all configurations and evaluated releases. The patient table contains the anonymized figure identifier, source dataset, selection group, pair and phenotype percentile. Membership and transformation tables preserve all target observations. Full-cohort means and medians for the one-day configurations were checked against 528 stored summary statistics with relative and absolute tolerance $10^{-9}$. Figures are reproducible from per-window metrics and patient-level audit outputs.

The analysis evaluates membership under the specified attack and clinical agreement with the background training population. It does not establish protection against an adaptive attacker, demographic fairness, or downstream clinical validity. All results derive from one training replicate; confidence intervals over independent training runs are therefore unavailable.
\end{document}
''')
# One editable body is shared by the combined draft and the optional standalone file.
full='\n'.join(p)
preamble, content = full.split(r'\begin{document}', 1)
content = content.rsplit(r'\end{document}', 1)[0].strip()
setup = r'''% Shared supplementary content. Edit here for the collaborative manuscript.
% Regenerating with tools/build_supplement.py replaces this file.
\begingroup
\setcounter{figure}{0}
\setcounter{table}{0}
\renewcommand{\thefigure}{S\arabic{figure}}
\renewcommand{\thetable}{S\arabic{table}}
\renewcommand{\theHfigure}{supp.\arabic{figure}}
\renewcommand{\theHtable}{supp.\arabic{table}}
'''
# Disabled 2026-11-28: sections/06_supplementary.tex is now edited by hand (S1-S4 renumbering,
# DiM-TS checkpoint figure, labels, uGMI and wording changes); regenerating it would undo them.
# The standalone supplementary.tex wrapper is no longer used (the supplement is built into main.tex).
# (R/'sections/06_supplementary.tex').write_text(setup + content + '\n\\clearpage\n\\endgroup\n')
# (R/'supplementary.tex').write_text(preamble + '\\begin{document}\n\\input{sections/06_supplementary}\n\\end{document}\n')
print('Supplement text not written (disabled; see comment above)')
