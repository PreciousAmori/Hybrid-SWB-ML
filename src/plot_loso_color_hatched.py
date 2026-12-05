"""Redraw LOSO R² comparison and manuscript Figure 6; no model fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
ROOT=Path(os.getenv('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
SRC=ROOT/'results/loso'; OUT=ROOT/'results/manuscript/loso'; OUT.mkdir(parents=True,exist_ok=True)
SITES=['brule','irt','vri','northplatte','scal']
LABELS=['Brule','Mead-IRT','Mead-VRI','North Platte','Clay Center']
MODES=['mechanistic','pure','hybrid']; LABEL=['M1: SWB','M2: Pure ML','M3: Hybrid ML']
STYLES=[dict(facecolor='#A6A6A6',hatch=''),dict(facecolor='#7296B8',hatch='///'),dict(facecolor='#27866C',hatch='xxx')]
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'hatch.linewidth':.65,'axes.spines.top':False,'axes.spines.right':False})
base=pd.read_csv(SRC/'loso_mechanistic_baseline.csv'); allm=pd.read_csv(SRC/'loso_performance_summary.csv'); chosen=pd.read_csv(SRC/'loso_cv_selected_models.csv')
assert len(base)==5 and len(allm)==35 and len(chosen)==10
x=np.arange(5)
def values(d,metric):
    a=d.set_index(['framework','site']); assert a.index.is_unique
    v=np.array([[a.loc[(m,s),metric] for s in SITES] for m in MODES],float)
    assert np.isfinite(v).all(); return v

def bars(ax,v):
    for j in range(3): ax.bar(x+(j-1)*.25,v[j],width=.23,edgecolor='black',linewidth=.7,**STYLES[j])
    ax.set_xlim(-.5,4.5); ax.axhline(0,color='black',lw=.8); ax.grid(axis='y',color='.85',linewidth=.5); ax.set_axisbelow(True)
    ax.set_xticks(x,LABELS,rotation=35,ha='right')

def broken(top,bottom,v,low):
    # No endpoint may be hidden by the omitted interval.
    assert not ((v> -1.25)&(v< -.5)).any(), 'R² endpoint in axis break; adjust limits.'
    bars(top,v); bars(bottom,v)
    top.set_ylim(-.5,1); bottom.set_ylim(low,-1.25)
    top.yaxis.set_major_locator(MultipleLocator(.25)); bottom.yaxis.set_major_locator(MultipleLocator(1))
    top.spines['bottom'].set_visible(False); bottom.spines['top'].set_visible(False)
    top.tick_params(axis='x',bottom=False,labelbottom=False)
    for ax,y in [(top,0),(bottom,1)]:
        ax.plot([-.012,.012],[y-.025,y+.025],transform=ax.transAxes,color='black',clip_on=False,lw=.9)
        ax.plot([.988,1.012],[y-.025,y+.025],transform=ax.transAxes,color='black',clip_on=False,lw=.9)

def save(fig,name):
    fig.legend(handles=[Patch(edgecolor='black',linewidth=.7,label=l,**s) for l,s in zip(LABEL,STYLES)],loc='upper center',ncol=3,frameon=False)
    for ext in ['png','pdf']: fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)

sets=[pd.concat([base,allm[allm.model.eq(a)&allm.framework.isin(MODES[1:])]]) for a in ['RF','GB','XGB']]
sel=pd.concat([base,chosen]); low=min(-2,np.floor(min(values(d,'r2').min() for d in sets)))
fig=plt.figure(figsize=(12,5)); gs=fig.add_gridspec(2,3,height_ratios=[2.4,1],hspace=.10,wspace=.20,top=.83,bottom=.22)
for i,(a,d) in enumerate(zip(['RF','GB','XGB'],sets)):
    t=fig.add_subplot(gs[0,i]); b=fig.add_subplot(gs[1,i]); broken(t,b,values(d,'r2'),low); t.set_title(a)
    if i==0: t.set_ylabel('R²')
    else: t.tick_params(labelleft=False); b.tick_params(labelleft=False)
save(fig,'LOSO_R2_color_hatched')
fig=plt.figure(figsize=(13,5)); gs=fig.add_gridspec(2,3,height_ratios=[2.4,1],hspace=.10,wspace=.32,top=.83,bottom=.22)
for i,(metric,label) in enumerate([('rmse','RMSE (mm)'),('r2','R²'),('bias_y_minus_yhat','Bias (mm)')]):
    v=values(sel,metric)
    if metric=='r2':
        ax=fig.add_subplot(gs[0,i]); b=fig.add_subplot(gs[1,i]); broken(ax,b,v,low)
    else:
        ax=fig.add_subplot(gs[:,i]); bars(ax,v)
        if metric=='rmse': ax.set_ylim(bottom=0)
    ax.set_ylabel(label); ax.set_title(f'({chr(97+i)})',loc='left',fontweight='bold')
save(fig,'Figure_6_color_hatched')
print('Saved color-hatched figures to',OUT)
