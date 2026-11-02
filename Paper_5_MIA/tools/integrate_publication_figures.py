# One-time migration, already applied on 2026-09-29. Do not rerun on the revised manuscript.
"""Integrate validated CGM figures without changing the manuscript section order."""
from pathlib import Path
from zipfile import ZipFile
import json
import pandas as pd
R=Path(__file__).resolve().parents[1]
backup=R/'tmp/pdfs/before_figure_integration.zip'
if not backup.exists():
 with ZipFile(backup,'w') as z:
  for p in [R/'main.tex',R/'refs.bib',*sorted((R/'sections').glob('*.tex'))]:z.write(p,p.relative_to(R))
G=R/'sections/generated';G.mkdir(exist_ok=True)
figs=[('design','fig1_design',r'''Study population and patient-level membership evaluation.
\textbf{a}, The 506 eligible participants comprised 475 background participants, 13 consistently atypical targets, 13 matched controls and five participants with unstable outlier selection who were excluded from model fitting and target evaluation. Three release configurations were evaluated.
\textbf{b}, For each target, the model including that target was compared with the 25 models including other targets, which did not contain the target under evaluation.
\textbf{c}, Retained one-day window counts for the 13 matched pairs; circles and crosses overlap because the counts are equal within each pair. Pair labels are reused in Fig.~\ref{fig:patients}.
\textbf{d}, The copy-paste positive control yielded nominal membership detection in 26/26 targets in each configuration. Detection uses a one-sided empirical rank threshold of $p<0.05$ with 25 non-member references; counts are descriptive, unadjusted for multiple patients, and derive from one training replicate.'''),
('clinical','fig2_clinical',r'''Clinical CGM distributions in one-day glucose releases.
\textbf{a--c}, Empirical cumulative distributions of mean absolute glucose change (MAG), time in range (TIR), and time below range (TBR).
\textbf{d}, Kolmogorov--Smirnov (KS) distances for all 20 core metrics; lower values indicate closer agreement with the real reference. Threshold labels are in mg/dL and reflect the implemented interval boundaries.
\textbf{e}, Distribution of the longest low-glucose event below 70 mg/dL in each window, including windows with no qualifying event (zero duration). Events require at least 15 consecutive minutes below threshold and include boundary-censored events; durations describe only the observed part of each window.
Each curve uses all 5,741 windows in its set. Real windows come from the 475 background participants; synthetic windows come from the background release of each model. Dashed grey curves denote the copy-paste control. These are descriptive, window-weighted distributions from one release per model; no confidence bands or independent-patient interpretation of the window counts is implied. Supplementary Fig.~S1 covers all configurations.'''),
('patients','fig3_patients',r'''CGM phenotypes and membership evidence across the 26 target patients.
\textbf{a}, Six CGM characteristics, calculated as within-patient medians across real one-day windows and expressed as percentile ranks among all 506 participants. The adjacent track denotes source study. A01--A13 denote atypical targets and C01--C13 their matched controls; equal suffixes identify a pair.
\textbf{b}, Membership scores standardized by the corresponding non-member reference standard deviation, shown for DiM-TS and our model. Open circles mark nominal empirical $p<0.05$; these ranks are not inferred from a Gaussian distribution of the displayed $z$ scores. The shared colour scale spans positive and negative scores symmetrically. 1d+B denotes one-day CGM with basal insulin.
\textbf{c}, DiM-TS detections in each group, with denominators of 13 throughout. All targets are shown; results derive from one training replicate with shared models. Study composition differs between groups, so this display describes the selected patients and does not establish an independent association of physiology with membership risk.'''),
('ablation','fig4_representation',r'''Temporal representation changes membership detection in DiM-TS releases.
\textbf{a}, Detected targets among 26 patients under seven transformations in each configuration. Every transformation was applied to both real and synthetic windows, including the non-member references.
\textbf{b}, Mathematical properties of sorting equally spaced samples within a window: the value distribution and its summaries are preserved, whereas the original time ordering is removed. This panel describes the operation, not a measured clinical benefit.
\textbf{c--e}, Paired patient scores before and after sorting for one-day CGM, one-day CGM with basal insulin, and seven-day CGM, respectively. Each line connects the same target across the two representations; all 13 atypical patients and 13 controls are included. Scores are standardized within each representation using its 25 non-member references; vertical axes differ across configurations. The dotted line marks zero standardized effect, not a significance threshold. Counts use nominal, unadjusted empirical $p<0.05$ from one training replicate. Reduced detection by this attack is not a guarantee of privacy.''')]
for label,filename,caption in figs:
 (G/f'figure_{label}.tex').write_text('\\begin{figure}[p]\n\\centering\n\\includegraphics[width=\\linewidth]{figs/publication/'+filename+'.pdf}\n\\caption{'+caption+'}\n\\label{fig:'+label+'}\n\\end{figure}\n')

p=R/'sections/02_results.tex';s=p.read_text()
# Drop obsolete editorial comments but retain all live section headings and their order.
s='\n'.join(line for line in s.splitlines() if not line.lstrip().startswith('%'))+'\n'
s=s.replace('13 with atypical glycaemic profiles and 13 controls matched on recording duration.',
 '13 with consistently atypical profiles and 13 controls matched on the number of retained windows.')
s=s.replace('which released records were directly resampled from the training set.',
 'which released records were directly resampled from the training set.\n\n\\input{sections/generated/figure_design}')
s=s.replace('For the best baseline generator DiM-TS, \nit achieved', 'DiM-TS achieved')
start=s.index('In a separate real-recording retrieval analysis,')
end=s.index('\\subsection{Synthetic releases',start)
s=s[:start]+'''These configuration-level changes do not establish a protective effect of adding basal insulin, because neither the attack nor the release composition isolates a causal effect of that channel.\n\n'''+s[end:]
start=s.index('To complement the embedding-based fidelity assessment,')
end=s.index('\\subsection{Membership leakage',start)
s=s[:start]+r'''To complement the embedding-based fidelity assessment, we compared distributions of 20 core CGM metrics between real and synthetic windows (Fig.~\ref{fig:clinical}; Table~\ref{tab:utility}). The primary reference comprised the 5,741 retained windows from the 475 background participants, matching the population used to train the evaluated background releases. All three synthetic sets contained 5,741 windows. Thirteen additional metrics were retained in the supplementary source data; seven-day windows additionally permitted MODD and ADRR. Full-cohort reference sensitivity and results for the other configurations are provided in the Supplementary Information.

For one-day glucose, our model preserved both glucose-control and variability distributions. Median MAG was 2.74 mmol/L/h versus 2.81 mmol/L/h in the real background data, and median CONGA-1 was 2.25 versus 2.27 mmol/L. Median TIR was 76.39\% versus 76.74\%. The corresponding KS distances were 0.043 for MAG, 0.017 for CONGA-1 and 0.010 for TIR. MAG measures the rate of absolute glucose change and is distinct from MAGE, whose median excursion amplitude was 4.62 mmol/L in our release and 4.58 mmol/L in the reference.

DiM-TS showed a different pattern. Its median MAG was 2.07 mmol/L/h and median glucose variability percentage was 25.00\%, compared with 40.97\% in the real reference; their KS distances were 0.423 and 0.432. However, its MAGE distribution remained relatively close to the reference (KS 0.028), showing that reduced change rate and reduced excursion amplitude are not interchangeable descriptions of variability.

Low-glucose exposure was zero in many individual windows, making the full distribution informative beyond its median. Mean time below 54 mg/dL was 0.55\% in both the real reference and our release, compared with 0.32\% for DiM-TS. The corresponding KS distances were 0.010 and 0.120. Event structure provided a complementary description: windows contained a mean of 1.10 qualifying episodes below 70 mg/dL in the real data, 1.07 in our release and 0.79 in DiM-TS. The distribution of the longest observed episode is shown in Fig.~\ref{fig:clinical}e; boundary-truncated episodes were retained. Joint distributions of mean glucose with CV and TIR with TBR are shown in Supplementary Fig.~S2. These results describe fidelity of window-level CGM characteristics, rather than downstream clinical efficacy or patient-level equivalence.

\input{sections/generated/figure_clinical}
\input{sections/generated/clinical_table}

'''+s[end:]
s=s.replace('rather than the 13 controls matched on recording duration.', 'rather than the 13 controls matched on retained window count.')
anchor='was not restricted to the study\'s definition of atypical glycaemic profiles.'
s=s.replace(anchor,anchor+r'''

Figure~\ref{fig:patients} aligns these results with each target's glucose level, variability and low-glucose burden. The patient groups differed in study composition: 10 of 13 atypical targets came from Loop, whereas 10 of 13 controls came from DCLP3. Because the groups were selected rather than sampled at random, these displays do not isolate physiological atypicality from source-study differences.

\input{sections/generated/figure_patients}
''')
# Existing mechanism section: keep its sequence and measured counts; remove duplicate patient paragraph.
start=s.index('We compared membership detection before and after sorting')
end=s.index('\\subsection{Membership detection in DiM-TS',start)
s=s[:start]+r'''\input{sections/generated/figure_ablation}

'''+s[end:]
start=s.index('\\subsection{Membership detection in DiM-TS')
s=s[:start]+r'''\subsection{Membership detection in DiM-TS varies with signal representation}
\label{subsec:representation}

The transformation results have a specific interpretation in CGM terms. For equally spaced, complete windows, sorting preserves mean glucose, SD, CV, time in each glucose range and the full value distribution. It changes the segmentation and ordering of glucose excursions and removes their original temporal location (Fig.~\ref{fig:ablation}b). Consequently, the reduced detection after sorting indicates sensitivity of this attack to information beyond these unordered CGM summaries. Mean subtraction also preserves absolute within-window differences, but changes clinical threshold occupancy and makes CV inappropriate when the mean approaches zero. First differences are glucose changes, not absolute glucose concentrations, and cannot be interpreted using the original TIR or TBR thresholds.

Paired patient scores generally decreased after sorting (Fig.~\ref{fig:ablation}c--e), although some membership detections remained. In one-day glucose, the atypical group changed from 8/13 to 7/13 detections and the control group from 10/13 to 1/13. With basal insulin, the corresponding counts changed from 7/13 to 6/13 and from 7/13 to 2/13; with seven-day glucose they changed from 8/13 to 6/13 and from 12/13 to 1/13. These are descriptive changes within the selected groups, with shared reference models and limited empirical-rank resolution. They do not identify a specific glycaemic event as the cause of leakage, establish a mechanism shared by other generators, or show that sorted releases are clinically useful or safe to share.
'''
p.write_text(s)

p=R/'sections/04_methods.tex';s=p.read_text()
s=s.replace('giving 6{,}072 windows.', 'giving 6{,}072 retained windows in each evaluated configuration. Of these participants, 13 were consistently atypical targets, 13 were controls and five had unstable outlier selection across seeds. The remaining 475 participants formed the background population (5{,}741 windows).')
s=s.replace('The same subject set is used for both\ndata compositions,', 'The same subject set is used across the three\nrelease configurations,')
s=s.replace('A window is one gap-free calendar day\nof 288 consecutive samples;', 'One-day windows contain 288 consecutive samples from a complete calendar day; seven-day windows contain 2{,}016 samples spanning seven consecutive complete days. The retained dataset has 6{,}072 windows per configuration, with 137 windows in each target group and 57 from the five excluded participants. For one-day windows,')
s=s.replace('partial and interrupted days are discarded rather\nthan imputed,', 'partial and interrupted days are discarded rather\nthan imputed,')
start=s.index('Atypical subjects were identified')
end=s.index('\\subsection{Paired membership-inference design}',start)
s=s[:start]+r'''Atypical subjects were selected by consensus across 13 outlier-detection methods, encompassing clinical summaries, trajectory shape, distributional distances and learned representations. These were methods rather than 13 individual clinical metrics. Each method flagged the highest-scoring 25 of 506 participants (approximately 5\%); at least seven methods had to flag a participant for consensus selection. The procedure was repeated with seeds 2026, 7, 101 and 999. Thirteen participants selected under all four seeds formed the atypical target group. Five participants selected under one to three seeds were excluded from the targets, control pool and background population.

\subsection{Control matching}\label{subsec:matching}
Controls were selected from 390 participants who were never flagged by any screening method under any of the four seeds. One control was assigned to each atypical target. The retained one-day window count was identical within each of the 13 pairs (4--24 windows per target; Fig.~\ref{fig:design}c). Total available recording days differed within pairs, so equality of the analysed window counts should not be interpreted as equality of total follow-up. Controls were not matched on glycaemic features or source study. The resulting source-study imbalance is reported alongside the patient-level results.

'''+s[end:]
start=s.index('Seven arms were evaluated:')
end=s.index('\\subsection{Membership statistic}',start)
s=s[:start]+r'''The primary comparison included our flow-matching model, DiM-TS, FourierDiffusion, DiffWave, Diffusion-TS and a copy-paste positive control that resamples training windows with replacement. Our model uses structured masking of contiguous time blocks or window level and temporal pooling of level-associated bottleneck channels. The unmodified backbone was additionally evaluated in the one-day configurations; its nominal detection counts were 1/26 in both, compared with 1/26 and 3/26 for the complete model. These observations do not establish an independent privacy benefit of the added components. TODO --- provide the architecture specification, model citations, checkpoint selection and verified training budgets for every generator.

'''+s[end:]
# Explicit empirical statistic and reproducible transformation protocol.
start=s.index('Evaluating the same statistic\nagainst those 25 releases')
end=s.index('No\nadditional training is required.',start)+len('No\nadditional training is required.')
s=s[:start]+r'''Let $d_{tj}$ denote the mean nearest-neighbour distance from the real windows of target $t$ to release $j$, and let $\bar d_{t,-t}$ be the mean of the 25 non-member distances. We report the centred effect $\Delta_t=\bar d_{t,-t}-d_{tt}$ and standardized score $z_t=\Delta_t/(s_{t,-t}+10^{-12})$, where $s_{t,-t}$ is the sample standard deviation of the non-member distances. The empirical one-sided value is $p_t=[1+\sum_{j\ne t}\mathbf{1}(d_{tj}\leq d_{tt})]/26$, with ties counted conservatively. Nominal detection is $p_t<0.05$; the smallest attainable value is $1/26$. These patient-level screens are not adjusted for testing multiple patients. The displayed standardized scores are descriptive and are not interpreted using Gaussian significance thresholds. No additional training is required.'''+s[end:]
start=s.index('\\subsection{Glycaemic utility metrics}')
end=s.index('\\subsection{Statistical analysis}',start)
s=s[:start]+r'''\subsection{Glycaemic utility metrics}\label{subsec:utility}
Clinical fidelity was evaluated on the background release of each generator against the 5{,}741 real windows from its 475-participant training population. The 506-participant real dataset was retained as a sensitivity reference. We used a fixed core battery of 20 metrics: MAG, GVP, J-index, CONGA-1, SD, MAGE, CV, time below 54 mg/dL, LBGI, time below 70 mg/dL, M-value, IGC, GRADE, time in 70--180 mg/dL, HBGI, time at or above 180 mg/dL, time at or above 140 mg/dL, the hyperglycaemic GRADE fraction, mean glucose, and time at or above 250 mg/dL. This battery draws on established CGM measures, including the comparisons of Moscard\'{o} et al.~\cite{Moscardo2020Metrics}; its implementation and additional metrics are documented in the Supplementary Information. MODD and ADRR were additionally computed for seven-day windows, giving 22 core outputs in that configuration. Thirteen additional measures were retained separately, giving 33 and 35 total battery outputs for one- and seven-day windows, respectively.

Glucose-valued metrics were converted using 18.0182 mg/dL per mmol/L. MAG is the sum of absolute adjacent glucose differences divided by elapsed hours, expressed in mmol/L/h. MAGE is the mean amplitude of adjacent turning-point excursions exceeding one within-window SD, including rises and falls; it is implementation-dependent and distinct from MAG. CV is 100 times SD divided by mean glucose. TIR was implemented as $70\leq G<180$ mg/dL; high-glucose proportions include values equal to their stated threshold, while low-glucose proportions use strict inequalities. These implementation boundaries are reported explicitly rather than assumed to be identical to all consensus definitions~\cite{Battelino2019TimeInRange}.

Metrics are summarized by window-level medians and quartiles, with means explicitly identified when describing low-glucose exposure or event counts. Distribution agreement is assessed descriptively by KS and Wasserstein distances. Zero-valued windows are retained. No independent-patient inference is made from the number of windows. The one- and seven-day summaries characterize windows, not long-term clinical control in individuals. Joint-phenotype plots retain all observations; their lines connect within-set, equal-frequency-bin medians and are descriptive.

For low-glucose events, at least three consecutive five-minute readings below 70 or 54 mg/dL start an event; three consecutive readings at or above the same threshold end it. Brief recoveries are included within the observed event span. This threshold-specific implementation is distinguished from consensus definitions that may use a common recovery threshold~\cite{Danne2017CGM}. Events touching a window boundary are retained and flagged as censored; their duration is restricted to the observed window. The two low-glucose thresholds are nested and their event counts are not summed. Clock-based metrics were not interpreted clinically because source timezones were not verified.

\subsection{Signal transformations}\label{subsec:transforms}
For DiM-TS, the audit was repeated after seven representations: original samples, non-overlapping hourly means, subtraction of each window/channel mean, within-window/channel standardization, first temporal differences, within-window/channel sorting, and sorting after first differencing. Standardization divided by the within-window standard deviation plus $10^{-6}$. Sorting was performed separately for each channel and therefore also alters cross-channel alignment in the two-channel configuration. For each target and transformation, every synthetic release was subsampled to a common size, the same transformation was applied to the real windows and all releases, and the 25 non-member references were recomputed. Sorting properties in Fig.~\ref{fig:ablation}b follow from preservation of the equally weighted value multiset and do not represent a separate clinical intervention experiment.

'''+s[end:]
s=s.replace('Per-patient membership scores are Mann--Whitney statistics of the two distance\ndistributions, normalised to the unit interval. ', 'The primary per-patient statistic, empirical rank and standardized display score are defined above. ')
p.write_text(s)

p=R/'sections/00_frontmatter.tex';s=p.read_text().replace('We compare seven generation approaches across three release','We compare five learned generators and a resampling control across three release');p.write_text(s)
p=R/'sections/03_discussion.tex';s=p.read_text()
s=s.replace('The chance expectation is 1.3. The\nsame instrument detects a deliberate memoriser in 26 of 26 patients, so the\npower is not in question.', 'The empirical ranks have a resolution of 1/26. The same instrument detects a deliberate memoriser in 26 of 26 patients, validating that positive control without establishing sensitivity to every form of leakage.')
s=s.replace('which is the chance rate,\nat the best generation fidelity', 'under this attack,\nat the best generation fidelity')
s=s.replace('Third, ``atypical\'\' here is defined by one family\nof distributional metrics on one cohort; that the arms did not separate is\nevidence about this definition, not about every notion of an unusual patient.', 'Third, atypicality was defined by consensus across a specified set of screening methods in one cohort. The groups also differed in source-study composition, so their comparison does not isolate physiology from study-specific factors. The absence of clear group separation is not evidence of equivalence.')
p.write_text(s)
p=R/'sections/05_backmatter.tex';s=p.read_text().replace('\\bmhead{Supplementary information}\nTODO.', '\\bmhead{Supplementary information}\nSupplementary Information provides clinical fidelity across all configurations, joint CGM phenotypes, the core and additional metric definitions, and reference-population sensitivity. Machine-readable source data accompany the figures.');p.write_text(s)
p=R/'refs.bib';s=p.read_text()
if 'Moscardo2020Metrics' not in s:
 s+=r'''
@article{Moscardo2020Metrics,
 author = {Moscard\'{o}, Vanessa and Herrero, Pau and Reddy, Monika and Hill, Nathan R. and Georgiou, Pantelis and Oliver, Nick},
 title = {Assessment of Glucose Control Metrics by Discriminant Ratio},
 journal = {Diabetes Technology \& Therapeutics}, year = {2020}, volume = {22}, number = {10}, pages = {719--726}, doi = {10.1089/dia.2019.0415}
}
@article{Danne2017CGM,
 author = {Danne, Thomas and Nimri, Revital and Battelino, Tadej and Bergenstal, Richard M. and Close, Kelly L. and DeVries, J. Hans and others},
 title = {International Consensus on Use of Continuous Glucose Monitoring},
 journal = {Diabetes Care}, year = {2017}, volume = {40}, number = {12}, pages = {1631--1640}, doi = {10.2337/dc17-1600}
}
'''
p.write_text(s)
print('Integrated figure floats, clinical table and verified data corrections')
