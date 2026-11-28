"""Reproduce manuscript figures from the supplied CGM analysis outputs.
All exclusions, reference populations and descriptive statistics are exported.
"""
from pathlib import Path
import json
import os
os.environ.setdefault('MPLCONFIGDIR', '/tmp/mia-mpl')
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp, wasserstein_distance, percentileofscore, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm, ListedColormap
from matplotlib.patches import FancyBboxPatch
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'addon_data/extracted/results'
OUT = ROOT/'figs/publication'; SRC=ROOT/'figs/source_data'; TEX=ROOT/'sections/generated'
for p in [OUT,SRC,TEX]: p.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','DejaVu Sans'],
 'font.size':7.5,'axes.titlesize':8,'axes.labelsize':7.5,'xtick.labelsize':7,'ytick.labelsize':7,
 'legend.fontsize':7,'legend.frameon':False,'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.top':False,
 'axes.spines.right':False,'axes.linewidth':0.7,'lines.linewidth':1.35,'savefig.facecolor':'white'})
W=176/25.4
COL={'real':'#343A40','ours':'#167D9A','dimts':'#C16C3C','copy_paste':'#8C9399',
 'outlier':'#86609A','control':'#527E69'}
LABEL={'real':'Real background','ours':'CGM-FM','dimts':'DiM-TS','copy_paste':'Copy-paste'}
CELLS=['d1_c1','d1_c2','d7_c1']; CELL=['1 day, CGM','1 day, CGM + basal','7 days, CGM']
CORE=['MAG','GVP %','J-index','CONGA-1','SD','MAGE','CV %','%T<54','LBGI','%T<70','M-value','IGC','GRADE','%T70-180','HBGI','%T>180','%T>140','%GRADEhyper','平均血糖','%T>250']
NAMES={'平均血糖':'Mean glucose','中位血糖':'Median glucose','%T70-180':'TIR [3.9, 10.0)',
 '%T<70':'TBR <3.9','%T<54':'TBR <3.0','%T>180':'TAR ≥10.0','%T>250':'TAR ≥13.9',
 '%T>140':'TAR ≥7.8','%GRADEhyper':'GRADE hyper (%)','%GRADEhypo':'GRADE hypo (%)',
 'PGS(近似)':'PGS approximation'}
MG=18.0182
UNITCONV={'MAG':MG,'CONGA-1':MG,'CONGA-2':MG,'CONGA-4':MG,'SD':MG,'MAGE':MG,'平均血糖':MG,'中位血糖':MG,'MODD':MG}
meta={c:json.loads((DATA/f'clinical/windows/{c}.meta.json').read_text()) for c in CELLS}
frames={c:pd.read_parquet(DATA/f'clinical/windows/{c}.parquet') for c in CELLS}
# uGMI replaces the 2018 GMI (2026-11-27): Bergenstal et al., Diabetologia 2026, mmol/mol form,
# converted to NGSP % with the IFCC-NGSP master equation. Mean glucose column is in mg/dL.
def ugmi_pct(mean_mgdl):
 ifcc=1/(0.07808/(np.asarray(mean_mgdl,float)/MG)+0.003889)-23.497
 return ifcc/10.929+2.15
for c in CELLS:
 frames[c]=frames[c].drop(columns=['GMI %']).assign(**{'uGMI %':ugmi_pct(frames[c]['平均血糖'])})
 for d in meta[c]['dictionary']:
  if d['name']=='GMI %': d['name']='uGMI %'
cohort=pd.read_csv(DATA/'phenotype/cohort506.csv').set_index('subject_id')
target=pd.read_csv(DATA/'phenotype/targets26.csv').set_index('subject_id')
target=target.sort_values(['role','pair'],key=lambda x:x.map({'outlier':0,'control':1}) if x.name=='role' else x)
ids=target.index.tolist(); anon={sid:f'{"A" if target.loc[sid,"role"]=="outlier" else "C"}{int(target.loc[sid,"pair"]):02}' for sid in ids}
member=json.loads((DATA/'matrix/membership_null.json').read_text())
mech=json.loads((DATA/'matrix/mechanism_null.json').read_text())

# Primary fidelity reference is the actual generator training population.
sets={c:{s:df[(df['set']==s)&((df['role']=='background') if s=='real' else True)].copy()
 for s in LABEL} for c,df in frames.items()}
for c in CELLS:
 assert len(sets[c]['real'])==5741 and sets[c]['real'].subject_id.nunique()==475
 for s in LABEL: assert len(sets[c][s])==5741
assert len(target)==26 and len(cohort)==506
assert set(CORE)==set(json.loads((DATA/'clinical/table.json').read_text())['d1_c1']['rows'])

summary=[]; sensitivity=[]; dictionary=[]
for c in CELLS:
 metrics=[d for d in meta[c]['dictionary'] if d['name'] in frames[c].columns]
 for item in metrics:
  m=item['name']; factor=UNITCONV.get(m,1)
  dictionary.append(dict(cell=c,**item,core20=m in CORE))
  a=sets[c]['real'][m].to_numpy(float)/factor
  full=frames[c].loc[frames[c]['set']=='real',m].to_numpy(float)/factor
  for s in LABEL:
   b=sets[c][s][m].to_numpy(float)/factor
   valid=np.isfinite(b);av=a[np.isfinite(a)];bv=b[valid]
   q=np.quantile(bv,[.25,.5,.75])
   row=dict(cell=c,set=s,metric=m,n=len(bv),missing=int((~valid).sum()),mean=bv.mean(),sd=bv.std(ddof=1),
     q1=q[0],median=q[1],q3=q[2],ks=ks_2samp(av,bv,method='asymp').statistic,wasserstein=wasserstein_distance(av,bv),
     zero_pct=100*(bv==0).mean())
   summary.append(row)
   if s!='real':
    f=full[np.isfinite(full)]
    sensitivity.append(dict(cell=c,set=s,metric=m,ks_background=row['ks'],ks_full_cohort=ks_2samp(f,bv,method='asymp').statistic))
S=pd.DataFrame(summary); S.to_csv(SRC/'clinical_summary.csv',index=False)
pd.DataFrame(dictionary).to_csv(SRC/'metric_dictionary.csv',index=False)
pd.DataFrame(sensitivity).to_csv(SRC/'reference_sensitivity.csv',index=False)
# Check the original full-cohort values against the supplied summary, preserving run identities.
after=json.loads((DATA/'clinical/after_strip.json').read_text());checks=0
for c in after:
 for s in LABEL:
  ref=after[c].get('real' if s=='real' else s+'/released',{})
  df=frames[c].loc[frames[c]['set']==s]
  for m,d in ref.items():
   d=d.get('dist',d)
   if d is None or m not in df: continue
   for stat,computed in [('mean',df[m].mean()),('median',df[m].median())]:
    assert np.isclose(computed,d[stat],rtol=1e-9,atol=1e-9),(c,s,m,stat)
    checks+=1

def export(fig,name):
 # Manuscript figures are now drawn in D3 (figs/d3, tools/render_d3_figure.sh). This script
 # still writes figs/source_data; its matplotlib drafts go to tmp/matplotlib_drafts only.
 out=ROOT/'tmp/matplotlib_drafts';out.mkdir(parents=True,exist_ok=True)
 fig.savefig(out/f'{name}.pdf');plt.close(fig);return
 fig.savefig(OUT/f'{name}.pdf')
 fig.savefig(OUT/f'{name}.svg')
 fig.savefig(OUT/f'{name}.png',dpi=300)
 plt.close(fig)

def panel(ax,letter,title):
 ax.text(0,1.08,letter,transform=ax.transAxes,fontweight='bold',fontsize=9,va='bottom')
 ax.set_title(title,loc='left',pad=12,x=.09)

def ecdf(ax,c,m,xlabel,legend=False):
 for s in LABEL:
  vals=np.sort(sets[c][s][m].to_numpy(float)/UNITCONV.get(m,1)); assert np.isfinite(vals).all()
  ax.step(vals,np.arange(1,len(vals)+1)/len(vals),where='post',color=COL[s],
          ls='--' if s=='copy_paste' else '-',lw=1 if s=='copy_paste' else 1.4,label=LABEL[s])
 ax.set_ylim(0,1.02);ax.set_xlabel(xlabel);ax.set_ylabel('Cumulative fraction')
 if legend:ax.legend()

def box(ax,x,y,w,h,text,color='#F1F4F5'):
 ax.add_patch(FancyBboxPatch((x+.012,y),w-.024,h,boxstyle='round,pad=0.012,rounding_size=0.02',
  facecolor=color,edgecolor='#BCC7CB',lw=.7))
 ax.text(x+w/2,y+h/2,text,ha='center',va='center',fontsize=7.5)

def arrow(ax,a,b):ax.annotate('',xy=b,xytext=a,arrowprops=dict(arrowstyle='->',lw=.85,color='#66747B'))

# Figure 1: study design with verified participant and matching counts.
f=plt.figure(figsize=(W,112/25.4));gs=f.add_gridspec(2,2,width_ratios=[1.23,1],height_ratios=[1,1],
 left=.09,right=.985,bottom=.12,top=.94,wspace=.28,hspace=.53)
a=f.add_subplot(gs[0,0]);a.set_axis_off();panel(a,'a','Cohort and release configurations');a.set_xlim(0,1);a.set_ylim(0,1)
box(a,.24,.73,.52,.2,'506 eligible participants')
for x,w,t in [(.0,.31,'475 background'),(.36,.31,'26 targets'),(.73,.26,'5 excluded')]:
 box(a,x,.36,w,.2,t);arrow(a,(.5,.72),(x+w/2,.58))
a.text(.51,.25,'13 atypical + 13 controls',ha='center',fontsize=7)
a.text(.5,.01,'1-day CGM  |  1-day CGM + basal  |  7-day CGM',ha='center',fontsize=7)
b=f.add_subplot(gs[0,1]);b.set_axis_off();panel(b,'b','Patient-level membership audit');b.set_xlim(0,1);b.set_ylim(0,1)
box(b,.03,.69,.93,.23,'Background + target t  →  member release','#E4F0F3')
box(b,.03,.32,.93,.23,'Background + another target\n25 non-member reference releases')
arrow(b,(.5,.3),(.5,.12));b.text(.5,.025,'Compare distances to real windows of target t',ha='center',fontsize=7)
c=f.add_subplot(gs[1,0]);panel(c,'c','Target windows are matched within pairs')
pair=target.pivot_table(index='pair',columns='role',values='d1_c1_n_windows')
pair.to_csv(SRC/'fig1_matching.csv');x=np.arange(1,14)
c.plot(x,pair.outlier,'o',color=COL['outlier'],ms=5,label='Atypical')
c.plot(x,pair.control,'x',color=COL['control'],ms=5,label='Control')
c.set_xticks([1,4,7,10,13]);c.set_xlabel('Matched pair');c.set_ylabel('Retained 1-day windows');c.set_ylim(0,28);c.legend(ncol=2,loc='upper right',fontsize=7)
d=f.add_subplot(gs[1,1]);panel(d,'d','Copy-paste positive control')
for i,cid in enumerate(CELLS):
 n=sum(z['p_emp']<.05 for z in member[cid+'/copy_paste']);assert n==26
 d.plot(n,2-i,'o',color=COL['real'],ms=5);d.text(n-.6,2-i+.18,'26/26',ha='right',fontsize=7)
d.set_xlim(0,28);d.set_xticks([0,13,26]);d.set_yticks([2,1,0],['1-day CGM','1-day + basal','7-day CGM']);d.set_ylim(-.5,2.6);d.set_xlabel('Patients with detected membership')
export(f,'fig1_design')

# Figure 2: core clinical distributions, all core-20 distance summaries, event structure.
f=plt.figure(figsize=(W,171/25.4));gs=f.add_gridspec(2,3,height_ratios=[1,1.7],
 left=.15,right=.98,bottom=.09,top=.9,wspace=.55,hspace=.54)
for i,(m,lab,title) in enumerate([('MAG','MAG (mmol/L/h)','Glucose change rate'),('%T70-180','TIR [3.9, 10.0) mmol/L (%)','Time in range'),('%T<54','TBR <3.0 mmol/L (%)','Low-glucose exposure')]):
 ax=f.add_subplot(gs[0,i]);ecdf(ax,'d1_c1',m,lab);panel(ax,chr(97+i),title)
 ax.set_xlim(left=0)
h=f.add_subplot(gs[1,:2]);panel(h,'d','Distribution agreement across 20 CGM metrics')
mat=S[(S.cell=='d1_c1')&S.metric.isin(CORE)].pivot(index='metric',columns='set',values='ks').loc[CORE,['ours','dimts','copy_paste']]
im=h.imshow(mat,aspect='auto',cmap='Blues',vmin=0,vmax=max(.35,mat.to_numpy().max()))
h.set_xticks(range(3),[LABEL[k] for k in mat.columns]);h.set_yticks(range(20),[NAMES.get(m,m) for m in CORE],fontsize=7)
for i in range(20):
 for j in range(3):h.text(j,i,f'{mat.iloc[i,j]:.3f}',ha='center',va='center',fontsize=7,color='white' if mat.iloc[i,j]>.21 else '#233440')
f.colorbar(im,ax=h,orientation='horizontal',fraction=.04,pad=.11,label='KS distance (lower is closer)')
e=f.add_subplot(gs[1,2]);panel(e,'e','Event persistence');ecdf(e,'d1_c1','hypo70_longest_min','Longest <3.9 mmol/L event (min)');e.set_xlim(left=0)
handles=[Line2D([0],[0],color=COL[s],ls='--' if s=='copy_paste' else '-',label=LABEL[s]) for s in LABEL]
f.legend(handles=handles,loc='upper center',bbox_to_anchor=(.54,.982),ncol=4,frameon=False)
export(f,'fig2_clinical')

# Figure 3: all subjects, with study annotation and distinct phenotype/reference-score scales.
features=['平均血糖','CV %','%T70-180','%T<70','MAG','CONGA-1']
fullmed=frames['d1_c1'].loc[frames['d1_c1']['set']=='real'].groupby('subject_id')[features].median()
P=np.array([[percentileofscore(fullmed[m],fullmed.loc[sid,m],kind='rank') for m in features] for sid in ids])
Z=np.column_stack([target[f'mia_z_{c}_{arm}'].to_numpy() for arm in ['dimts','ours'] for c in CELLS])
PV=np.column_stack([target[f'mia_p_emp_{c}_{arm}'].to_numpy() for arm in ['dimts','ours'] for c in CELLS])
maxz=np.nanmax(abs(Z));print('membership z range',np.nanmin(Z),np.nanmax(Z))
source=target[['study','role','pair']].copy();source['figure_id']=[anon[s] for s in ids]
for j,m in enumerate(features):source[m+'_cohort_percentile']=P[:,j]
source.to_csv(SRC/'fig3_patient_phenotypes.csv')
pd.DataFrame(PV,index=[anon[s] for s in ids],columns=[f'{a}/{c}' for a in ['dimts','ours'] for c in CELLS]).to_csv(SRC/'fig3_membership_p.csv')
pd.DataFrame(Z,index=[anon[s] for s in ids],columns=[f'{a}/{c}' for a in ['dimts','ours'] for c in CELLS]).to_csv(SRC/'fig3_membership_z.csv')
f=plt.figure(figsize=(W,169/25.4));gs=f.add_gridspec(2,3,width_ratios=[.38,2.6,2.55],height_ratios=[4.2,1.15],
 left=.095,right=.985,top=.915,bottom=.1,wspace=.3,hspace=.64)
st=f.add_subplot(gs[0,0]);ph=f.add_subplot(gs[0,1]);zz=f.add_subplot(gs[0,2])
studies=['Loop','DCLP3','DCLP5'];stcols=['#455F77','#A6BBC8','#DCE5E9']
st.imshow(np.array([studies.index(x) for x in target.study])[:,None],aspect='auto',cmap=ListedColormap(stcols),vmin=0,vmax=2)
st.set_yticks(range(26),[anon[s] for s in ids],fontsize=7);st.set_xticks([0],['Study'],rotation=90,rotation_mode='anchor',ha='right');st.tick_params(length=0)
phim=ph.imshow(P,aspect='auto',cmap='YlGnBu',vmin=0,vmax=100);panel(ph,'a','CGM phenotype')
ph.set_yticks([]);ph.set_xticks(range(6),['Mean','CV','TIR','TBR <3.9','MAG','CONGA-1'],rotation=45,ha='right',rotation_mode='anchor',fontsize=7)
zmax=max(1,np.max(np.abs(Z)));norm=TwoSlopeNorm(vmin=-zmax,vcenter=0,vmax=zmax)
zim=zz.imshow(Z,aspect='auto',cmap='RdBu_r',norm=norm);panel(zz,'b','Membership evidence')
zz.set_yticks([]);zz.set_xticks(range(6),['1d','1d+B','7d','1d','1d+B','7d']);zz.axvline(2.5,color='white',lw=2)
zz.text(1,-.85,'DiM-TS',ha='center',fontsize=7);zz.text(4,-.85,'CGM-FM',ha='center',fontsize=7)
for i,j in zip(*np.where(PV<.05)):zz.plot(j,i,'o',ms=2.7,mfc='none',mec='black',mew=.55)
for ax in [st,ph,zz]:ax.axhline(12.5,color='white',lw=2)
f.colorbar(phim,ax=ph,orientation='horizontal',fraction=.045,pad=.17,label='Percentile among 506 participants')
f.colorbar(zim,ax=zz,orientation='horizontal',fraction=.045,pad=.17,label='Non-member-standardized score z')
stpos=st.get_position(); phpos=ph.get_position(); st.set_position([stpos.x0,phpos.y0,stpos.width,phpos.height])
cc=f.add_subplot(gs[1,:]);panel(cc,'c','DiM-TS detections occur in both groups')
for j,group in enumerate(['outlier','control']):
 counts=[sum(r['p_emp']<.05 and r['group']==group for r in member[c+'/dimts']) for c in CELLS]
 xpos=np.arange(3)+(-.1 if j==0 else .1)
 cc.plot(xpos,counts,'o',ms=5,color=COL[group],label='Atypical' if group=='outlier' else 'Control')
 for x,n in zip(xpos,counts):cc.text(x,n+.65,f'{n}/13',ha='center',fontsize=7)
cc.set_xticks(range(3),CELL);cc.set_ylim(0,15);cc.set_yticks([0,5,10,13]);cc.set_ylabel('Detected patients');cc.legend(loc='lower left',ncol=2)
f.legend(handles=[Line2D([0],[0],marker='s',ls='',color=co,label=stt) for stt,co in zip(studies,stcols)],
 loc='upper left',bbox_to_anchor=(.09,1.0),ncol=3,frameon=False)
export(f,'fig3_patients')

# Figure 4: seven measured transformations + algebraic interpretation + paired patient evidence.
trans=['untouched','hourly','level','zscore','diff','sorted','diff+sorted']
tnames=['Original','Hourly averaging','Mean removal','Window z-score','First difference','Temporal-order removal','Differences + order removal']
counts=np.array([[mech[c][t]['n_sig'] for c in CELLS] for t in trans])
pd.DataFrame(counts,index=trans,columns=CELLS).to_csv(SRC/'fig4_detection_counts.csv')
f=plt.figure(figsize=(W,151/25.4));gs=f.add_gridspec(2,6,height_ratios=[1.25,1],
 left=.2,right=.985,bottom=.115,top=.93,wspace=1.0,hspace=.68)
a=f.add_subplot(gs[0,:3]);panel(a,'a','Membership detection')
im=a.imshow(counts,aspect='auto',cmap='Blues',vmin=0,vmax=26)
a.set_yticks(range(7),tnames,fontsize=7);a.set_xticks(range(3),['1d','1d + basal','7d'])
for i in range(7):
 for j in range(3):a.text(j,i,f'{counts[i,j]}/26',ha='center',va='center',fontsize=7,color='white' if counts[i,j]>14 else '#263B49')
b=f.add_subplot(gs[0,3:]);panel(b,'b','What is retained after temporal-order removal?');b.axis('off')
items=[('Mean, SD, CV','Retained'),('TIR, TBR, TAR','Retained'),('Value quantiles','Retained'),('Original temporal order','Removed'),('Event segmentation','Altered'),('Time-dependent variation','Altered')]
for i,(term,status) in enumerate(items):
 y=.94-i*.14;b.text(0,y,term,fontsize=7.1);b.text(.99,y,status,ha='right',fontsize=7.1,color='#167D9A' if status=='Retained' else '#9C5C39')
b.text(0,.04,'Algebraic properties for equally spaced samples',fontsize=7,color='#626B70')
paired=[]
for j,c in enumerate(CELLS):
 ax=f.add_subplot(gs[1,2*j:2*j+2]);panel(ax,chr(99+j),CELL[j])
 rr={r['target']:r for r in mech[c]['untouched']['rows']};ss={r['target']:r for r in mech[c]['sorted']['rows']}
 for sid in ids:
  vals=[rr[sid]['z'],ss[sid]['z']];grp=target.loc[sid,'role']
  ax.plot([0,1],vals,color=COL[grp],alpha=.55,lw=.7,marker='o',ms=2)
  paired.append(dict(cell=c,figure_id=anon[sid],group=grp,z_original=vals[0],z_sorted=vals[1],p_original=rr[sid]['p_emp'],p_sorted=ss[sid]['p_emp']))
 ax.axhline(0,color='#ACB4B8',ls=':',lw=.7);ax.set_xticks([0,1],['Original','Order removed']);ax.set_xlim(-.16,1.16)
 ax.set_ylabel('Standardized score z' if j==0 else '')
pd.DataFrame(paired).to_csv(SRC/'fig4_paired_scores.csv',index=False)
f.legend(handles=[Line2D([0],[0],color=COL[g],marker='o',label=l) for g,l in [('outlier','Atypical'),('control','Control')]],
 loc='lower center',bbox_to_anchor=(.56,.005),ncol=2,frameon=False)
export(f,'fig4_representation')

# Supplementary figures: all configurations; all battery metrics are exported in CSV.
f,axs=plt.subplots(1,3,figsize=(W,136/25.4),gridspec_kw=dict(left=.14,right=.975,bottom=.12,top=.9,wspace=.2))
for j,c in enumerate(CELLS):
 ax=axs[j];mat=S[(S.cell==c)&S.metric.isin(CORE)].pivot(index='metric',columns='set',values='ks').loc[CORE,['ours','dimts','copy_paste']]
 im=ax.imshow(mat,aspect='auto',cmap='Blues',vmin=0,vmax=.6);panel(ax,chr(97+j),CELL[j])
 ax.set_yticks(range(20),[NAMES.get(x,x) for x in CORE] if j==0 else [],fontsize=7)
 ax.set_xticks(range(3),['Ours','DiM-TS','Copy'],rotation=45,ha='right',rotation_mode='anchor')
 for row in range(20):
  for col in range(3):ax.text(col,row,f'{mat.iloc[row,col]:.2f}',ha='center',va='center',fontsize=7,color='white' if mat.iloc[row,col]>.32 else '#253744')
f.colorbar(im,ax=axs,orientation='horizontal',fraction=.04,pad=.13,label='KS distance to real background windows')
export(f,'figS1_clinical_configurations')

f,axs=plt.subplots(2,3,figsize=(W,116/25.4),gridspec_kw=dict(left=.095,right=.99,bottom=.12,top=.89,wspace=.45,hspace=.58))
joint=[]
for j,c in enumerate(CELLS):
 for i,(xm,ym,xlab,ylab) in enumerate([('平均血糖','CV %','Mean glucose (mmol/L)','CV (%)'),('%T70-180','%T<70','TIR (%)','TBR <3.9 mmol/L (%)')]):
  ax=axs[i,j];panel(ax,chr(97+i*3+j),CELL[j])
  # Equal-frequency conditional summaries use the full data; tied bin edges are merged.
  for s in ['real','ours','dimts']:
   df=sets[c][s];xx=df[xm].to_numpy()/UNITCONV.get(xm,1); yy=df[ym].to_numpy()
   rho=spearmanr(xx,yy).statistic
   joint.append(dict(cell=c,set=s,x=xm,y=ym,n=len(xx),spearman_rho=rho))
   ax.scatter(xx,yy,s=.6,alpha=.055,color=COL[s],rasterized=True)
   edges=np.quantile(xx,np.linspace(0,1,9));edges=np.unique(edges)
   med=[]
   for k in range(len(edges)-1):
    ix=(xx>=edges[k]) & ((xx<=edges[k+1]) if k==len(edges)-2 else (xx<edges[k+1]))
    med.append((np.median(xx[ix]),np.median(yy[ix])))
   m=np.array(med);ax.plot(m[:,0],m[:,1],color=COL[s],lw=1.2)
  ax.set_xlabel(xlab);ax.set_ylabel(ylab)
f.legend(handles=handles[:3],loc='upper center',bbox_to_anchor=(.53,.997),ncol=3)
pd.DataFrame(joint).to_csv(SRC/'joint_phenotype_correlations.csv',index=False)
export(f,'figS2_joint_phenotypes')

# Core-20 table in the main paper; all three configurations and all extra metrics in source data.
def texescape(t):return str(t).replace('%',r'\%').replace('≥',r'$\geq$').replace('<',r'$<$')
def lab(m):
 return {'%T70-180':r'TIR $3.9\leq G<10.0$ (\%)','%T<70':r'TBR $<3.9$ (\%)','%T<54':r'TBR $<3.0$ (\%)',
 '%T>180':r'TAR $\geq10.0$ (\%)','%T>250':r'TAR $\geq13.9$ (\%)','%T>140':r'TAR $\geq7.8$ (\%)',
 '平均血糖':'Mean glucose','%GRADEhyper':r'GRADE hyper (\%)'}.get(m,texescape(m))
lines=[r'\begin{table}[p]',r'\caption{Clinical CGM characteristics of one-day glucose windows. Values are medians [first, third quartiles].}',
 r'\label{tab:utility}',r'\centering\scriptsize\renewcommand{\arraystretch}{1.16}',r'\begin{tabular}{@{}lrrr@{}}',r'\toprule',r'Metric & Real background & CGM-FM & DiM-TS \\',r'\midrule']
# Table 2 的行序按临床阅读习惯:先 time in ranges(TIR、TBR 由轻到重、TAR 由轻到重),
# 再 SD 和 CV,最后其余指标。CORE 保持原顺序,它还决定源数据和其他图。
TABLE_BLOCKS=[['%T70-180','%T<70','%T<54','%T>140','%T>180','%T>250'],['SD','CV %'],
 ['平均血糖','MAGE','CONGA-1','MAG','GVP %','J-index','LBGI','HBGI','GRADE','%GRADEhyper','M-value','IGC']]
assert sorted(sum(TABLE_BLOCKS,[]))==sorted(CORE)
for b,block in enumerate(TABLE_BLOCKS):
 if b: lines.append(r'\addlinespace[3pt]')
 for m in block:
  vals=[]
  for s in ['real','ours','dimts']:
   z=S[(S.cell=='d1_c1')&(S.set==s)&(S.metric==m)].iloc[0]
   vals.append(f'{z["median"]:.2f} [{z.q1:.2f}, {z.q3:.2f}]')
  lines.append(lab(m)+' & '+' & '.join(vals)+r' \\')
lines += [r'\botrule',r'\end{tabular}',r'\par\smallskip\begin{minipage}{\linewidth}\footnotesize',
 r'Each set contains 5,741 windows; the real reference comprises 475 background participants. MAG is in mmol/L/h; mean glucose, SD, MAGE and CONGA-1 are in mmol/L. Thresholds in metric labels are in mmol/L and follow the implemented half-open intervals. GVP and CV are percentages; remaining composite measures retain their implementation-defined index scales. The summary is window-weighted; windows within a participant are not independent. Full distributions, copy-paste results, KS and Wasserstein distances, and the other release configurations are provided in the supplementary source data.',
 r'\end{minipage}',r'\end{table}']
(TEX/'clinical_table.tex').write_text('\n'.join(lines)+'\n')
report={'selfcheck_statistics':checks,'core20':CORE,'n_windows':{c:{s:len(v) for s,v in sets[c].items()} for c in CELLS},
 'clinical_medians':S[(S.cell=='d1_c1')&S.metric.isin(['MAG','MAGE','GVP %','CONGA-1','%T70-180','%T<54','hypo70_n'])].to_dict('records')}
(SRC/'build_summary.json').write_text(json.dumps(report,indent=2,ensure_ascii=False))
print('Full-cohort summary checks passed:',checks)
print(S[(S.cell=='d1_c1')&S.metric.isin(['MAG','MAGE','GVP %','CONGA-1','%T70-180','%T<54','hypo70_n'])][['set','metric','mean','median','q1','q3','ks']].to_string(index=False))
print('Figures and clinical table exported')
