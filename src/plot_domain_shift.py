"""Generate manuscript LOSO tables and figures from final saved results; no fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
SRC = ROOT / 'results/loso'
OUT = ROOT / 'results/manuscript/loso'
SITES = ['northplatte','brule','scal','irt','vri']
LABELS = dict(zip(SITES,['North Platte','Brule','Clay Center','Mead-IRT','Mead-VRI']))
COUNTS = dict(zip(SITES,[12087,9199,2900,7584,14000]))
MODES = ['mechanistic','pure','hybrid']
MODE_LABEL = dict(zip(MODES,['M1: SWB','M2: Pure ML','M3: Hybrid ML']))
COLORS = ['#999999','#7296B8','#27866C']
MET = ['rmse','mae','r2','bias_y_minus_yhat']
plt.rcParams.update({'font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})

def save(fig,name):
    for ext in ['png','pdf']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight')
    plt.close(fig)

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    shift=pd.read_csv(SRC/'domain_shift/domain_shift_statistics.csv')
    if set(shift.site)!=set(SITES):
        raise ValueError('Unexpected LOSO field identifiers')
    if shift.duplicated(['site','variable']).any():
        raise ValueError('Duplicate predictor-field records')
    # Predictor-only diagnostics: the reference target is not a predictor.
    d=shift[shift.group!='Target'].copy(); order=d.variable.drop_duplicates().tolist()
    names={'SWD_mech':'SWD mech.','SWD_prev_mm':'SWD prev.','RO_CN':'RO','ETa_SIMS':'ETa (SIMS)','pct_clay':'Clay','pct_sand':'Sand','pct_silt':'Silt','pct_om':'OM','Ksat_um_s':'Ksat','Precip_mm':'Precip.','ETref_mm':'ETref','T_high_C':'Tmax','T_low_C':'Tmin','SolarRad_MJ_m2_d':'Solar rad.','RelHum_pct':'RH','WindSpeed_m_s':'Wind speed','Cum_GDD_base10_Cd':'Cum. GDD','Irrigation_mm':'Irrigation','Cum_Irrigation_mm':'Cum. irrigation','N_kg_ha':'N rate'}
    fig,axes=plt.subplots(1,2,figsize=(10, max(8,len(order)*.31)),sharey=True,layout='constrained')
    for i,(ax,col,cmap,label) in enumerate(zip(axes,['smd','outside_train_range_pct'],['RdBu_r','viridis'],['Standardized mean difference','Outside training range (%)'])):
        mat=d.pivot(index='variable',columns='site',values=col).reindex(index=order,columns=SITES).to_numpy(float)
        lim=max(3,np.ceil(np.nanmax(abs(mat)))) if i==0 else 100
        cm=plt.get_cmap(cmap).copy(); cm.set_bad('#dddddd')
        im=ax.imshow(np.ma.masked_invalid(mat),aspect='auto',cmap=cm,vmin=-lim if i==0 else 0,vmax=lim)
        ax.set_xticks(range(5),[LABELS[s] for s in SITES],rotation=35,ha='right'); ax.set_yticks(range(len(order)),[names.get(v,v) for v in order]); ax.set_title(['(a) Predictor mean shifts','(b) Predictor range exceedance'][i],loc='left',fontweight='bold',fontsize=11)
        for r,c in np.ndindex(mat.shape):
            v=mat[r,c]
            if not np.isfinite(v):
                ax.text(c,r,'NA',ha='center',va='center',fontsize=8)
                continue
            if (i==0 and abs(v)>=1.5) or (i==1 and v>=50):
                rgb=np.array(im.cmap(im.norm(v))[:3])
                linear=np.where(rgb<=.04045,rgb/12.92,((rgb+.055)/1.055)**2.4)
                luminance=linear @ np.array([.2126,.7152,.0722])
                ax.text(c,r,f'{v:+.2f}' if i==0 else f'{v:.1f}%',ha='center',va='center',fontsize=9,fontweight='bold',color='black' if luminance>.179 else 'white')
        groups=d.drop_duplicates('variable').set_index('variable').loc[order,'group'].tolist()
        for k in range(1,len(groups)):
            if groups[k]!=groups[k-1]: ax.axhline(k-.5,color='black',lw=.7)
        fig.colorbar(im,ax=ax,label=label,shrink=.8)
    save(fig,'Figure_7_annotated')
    print('Saved annotated Figure 7 to',OUT)

if __name__=='__main__':
    main()
