"""Generate manuscript LOSO tables and figures from final saved results; no fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from docx import Document
from docx.shared import Inches, Pt
from docx.enum.section import WD_ORIENT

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

def table(df,name,caption,note):
    df.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig')
    doc=Document(); sec=doc.sections[0]; sec.orientation=WD_ORIENT.LANDSCAPE
    sec.page_width=Inches(11.7); sec.page_height=Inches(8.3)
    sec.left_margin=sec.right_margin=Inches(.65)
    sec.top_margin=sec.bottom_margin=Inches(.65)
    doc.styles['Normal'].font.name='Times New Roman'; doc.styles['Normal'].font.size=Pt(10)
    doc.add_paragraph(caption).runs[0].bold=True
    t=doc.add_table(rows=1,cols=len(df.columns)); t.style='Table Grid'
    from docx.oxml import OxmlElement
    t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
    for c,h in zip(t.rows[0].cells,df.columns): c.text=str(h); c.paragraphs[0].runs[0].bold=True
    for row in df.itertuples(index=False, name=None):
        cells = t.add_row().cells
        for c, col, v in zip(cells, df.columns, row):
            decimals = 2 if col in ['CV RMSE', 'RMSE', 'MAE', 'Bias'] else 3
            c.text = '–' if pd.isna(v) else (
                f'{v:.{decimals}f}' if isinstance(v, (float, np.floating)) else str(v)
            )   
    doc.add_paragraph(note); doc.save(OUT/f'{name}.docx')

def pretty(d):
    return d.assign(site=d.site.map(LABELS)) if 'site' in d else d.copy()

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    allm=pd.read_csv(SRC/'loso_performance_summary.csv')
    base=pd.read_csv(SRC/'loso_mechanistic_baseline.csv')
    chosen=pd.read_csv(SRC/'loso_cv_selected_models.csv')
    pooled=pd.read_csv(SRC/'loso_pooled_performance.csv')
    red=pd.read_csv(SRC/'loso_rmse_reduction.csv')
    shift=pd.read_csv(SRC/'domain_shift/domain_shift_statistics.csv')
    assert len(allm)==35 and len(base)==5 and len(chosen)==10 and len(red)==15 and len(pooled)==9
    assert not allm.duplicated(['site','framework','model']).any()
    assert not shift.duplicated(['site','variable']).any()
    assert set(shift.site)==set(SITES)
    for s in SITES:
        a=allm[allm.site==s]; assert len(a)==7 and (a.n_test_external==COUNTS[s]).all()
        for mode in MODES[1:]:
            b=a[a.framework==mode]; assert set(b.model)=={'RF','GB','XGB'}
            assert (b.n_iter==10).all() and (b.n_features==(55 if mode=='hybrid' else 51)).all()
            best=b.sort_values(['cv_rmse_mean','model']).iloc[0]
            c=chosen[(chosen.site==s)&(chosen.framework==mode)].iloc[0]
            assert best.model==c.model
            np.testing.assert_allclose(best[MET].astype(float),c[MET].astype(float),atol=1e-8)
        np.testing.assert_allclose(a[a.framework=='mechanistic'][MET].to_numpy(float),base[base.site==s][MET].to_numpy(float),atol=1e-8)
    assert (pooled.n_test_external==45770).all()
    assert np.isfinite(allm[MET]).all().all()
    # Dynamically verify pooled metrics against field-level results.
    assert not pooled.duplicated(['framework','model']).any()
    assert np.isfinite(pooled[MET]).all().all()

    for _, row in pooled.iterrows():
        mode, model = row['framework'], row['model']

        if model == 'CV-selected':
            subset = chosen[chosen.framework == mode]
        else:
            subset = allm[
                (allm.framework == mode) &
                (allm.model == model)
            ]

        assert len(subset) == 5
        assert set(subset.site) == set(SITES)

        weights = subset.n_test_external.to_numpy(float)

        assert weights.sum() == row['n_test_external']

        expected = {
            'rmse': np.sqrt(np.average(
                subset.rmse.to_numpy(float)**2,
                weights=weights
            )),
            'mae': np.average(
                subset.mae.to_numpy(float),
                weights=weights
            ),
            'bias_y_minus_yhat': np.average(
                subset.bias_y_minus_yhat.to_numpy(float),
                weights=weights
            )
        }

        for metric, value in expected.items():
            np.testing.assert_allclose(
                row[metric], value,
                rtol=0, atol=1e-6,
                err_msg=f'{mode}/{model}: {metric}'
            )

    print('SUCCESS: Pooled LOSO metrics verified dynamically.')
    sel=pd.concat([base,chosen],ignore_index=True)
    fig,axes=plt.subplots(1,3,figsize=(13,4.5)); x=np.arange(5)
    for i,(ax,metric,label) in enumerate(zip(axes,['rmse','r2','bias_y_minus_yhat'],['RMSE (mm)','R²','Bias (mm)'])):
        for j,mode in enumerate(MODES):
            vals=sel[sel.framework==mode].set_index('site').loc[SITES,metric]
            ax.bar(x+(j-1)*.25,vals,width=.24,color=COLORS[j],label=MODE_LABEL[mode])
        ax.set_xticks(x,[LABELS[s] for s in SITES],rotation=35,ha='right'); ax.set_ylabel(label)
        ax.axhline(0,color='black',lw=.7); ax.set_title(f'({chr(97+i)})',loc='left',fontweight='bold'); ax.grid(axis='y',alpha=.2); ax.set_axisbelow(True)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
    fig.tight_layout(rect=[0,0,1,.9]); save(fig,'Figure_6')
    # Predictor-only diagnostics: the reference target is not a predictor.
    d=shift[shift.group!='Target'].copy(); order=d.variable.drop_duplicates().tolist()
    names={'SWD_mech':'SWD mech.','SWD_prev_mm':'SWD prev.','RO_CN':'RO','ETa_SIMS':'ETa (SIMS)','pct_clay':'Clay','pct_sand':'Sand','pct_silt':'Silt','pct_om':'OM','Ksat_um_s':'Ksat','Precip_mm':'Precip.','ETref_mm':'ETref','T_high_C':'Tmax','T_low_C':'Tmin','SolarRad_MJ_m2_d':'Solar rad.','RelHum_pct':'RH','WindSpeed_m_s':'Wind speed','Cum_GDD_base10_Cd':'Cum. GDD','Irrigation_mm':'Irrigation','Cum_Irrigation_mm':'Cum. irrigation','N_kg_ha':'N rate'}
    fig,axes=plt.subplots(1,2,figsize=(10, max(8,len(order)*.31)),sharey=True,layout='constrained')
    for i,(ax,col,cmap,label) in enumerate(zip(axes,['smd','outside_train_range_pct'],['RdBu_r','viridis'],['Standardized mean difference','Outside training range (%)'])):
        mat=d.pivot(index='variable',columns='site',values=col).reindex(index=order,columns=SITES).to_numpy(float)
        lim=max(1,np.nanmax(abs(mat))) if i==0 else 100
        cm=plt.get_cmap(cmap).copy(); cm.set_bad('#dddddd')
        im=ax.imshow(np.ma.masked_invalid(mat),aspect='auto',cmap=cm,vmin=-lim if i==0 else 0,vmax=lim)
        ax.set_xticks(range(5),[LABELS[s] for s in SITES],rotation=35,ha='right'); ax.set_yticks(range(len(order)),[names.get(v,v) for v in order]); ax.set_title(f'({chr(97+i)})',loc='left',fontweight='bold')
        groups=d.drop_duplicates('variable').set_index('variable').loc[order,'group'].tolist()
        for k in range(1,len(groups)):
            if groups[k]!=groups[k-1]: ax.axhline(k-.5,color='black',lw=.7)
        fig.colorbar(im,ax=ax,label=label,shrink=.8)
    save(fig,'Figure_7')
    note='Bias = reference minus predicted SWD; positive values indicate underprediction. RMSE and MAE are in mm.'
    rename={'site':'Field','framework':'Configuration','model':'Algorithm','n_test_external':'n','rmse':'RMSE','mae':'MAE','r2':'R²','bias_y_minus_yhat':'Bias','cv_rmse_mean':'CV RMSE'}
    def display(a,cols):
        a=pretty(a[cols].copy()); a['framework']=a.framework.map(MODE_LABEL); return a.rename(columns=rename)
    
    ordered = allm.sort_values(
        ['site', 'framework', 'model'],
        key=lambda s: s.map({
            'brule': 0, 'irt': 1, 'vri': 2, 'northplatte': 3, 'scal': 4,
            'mechanistic': 0, 'pure': 1, 'hybrid': 2,
            'SWB': 0, 'RF': 1, 'GB': 2, 'XGB': 3
        })
    )                                                                                                                                                           
    table(display(ordered,['site','framework','model','n_test_external','cv_rmse_mean']+MET),'Table_S2','Table S2. Field- and algorithm-specific LOSO performance.',note+' CV RMSE is the mean grouped cross-validation RMSE; not applicable to SWB.')
    table(display(pooled,['framework','model','n_test_external']+MET),'Table_S3','Table S3. Pooled LOSO performance across all held-out plot-day records.',note+' Pooled metrics weight records rather than fields equally.')
    cols=['site','group','variable','train_n','test_n','smd','outside_train_range_pct','outside_train_p01_p99_pct']
    table(pretty(shift[cols]).rename(columns={'site':'Field','group':'Group','variable':'Predictor / target','train_n':'Train n','test_n':'Test n','smd':'SMD','outside_train_range_pct':'Outside range (%)','outside_train_p01_p99_pct':'Outside P01–P99 (%)'}),'Table_S4','Table S4. Distribution shifts for evaluated predictors and reference SWD.', 'SMD = held-out minus training mean divided by the square root of the mean of the two population variances. Percentages use nonmissing held-out observations.')
    a=red.pivot(index='site',columns='model',values='m2_to_m3_pct').loc[SITES,['RF','GB','XGB']].to_numpy()
    fig,ax=plt.subplots(figsize=(6,4)); im=ax.imshow(a,cmap='RdYlGn',vmin=-max(abs(a).max(),1),vmax=max(abs(a).max(),1),aspect='auto')
    ax.set_xticks(range(3),['RF','GB','XGB']); ax.set_yticks(range(5),[LABELS[s] for s in SITES])
    for i in range(5):
        for j in range(3): ax.text(j,i,f'{a[i,j]:.1f}%',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='RMSE reduction (%)'); save(fig,'Figure_S_LOSO_improvement')
    # Reference distributions from corrected master, with each LOSO development set.
    master=pd.read_parquet(ROOT/'data/TRAINING_MASTER_FINAL.parquet',columns=['Field','SWD_mm'])
    master.Field=master.Field.astype(str).str.strip().str.lower(); assert master.Field.value_counts().to_dict()==COUNTS
    assert np.isfinite(master.SWD_mm).all()
    fig,axes=plt.subplots(1,2,figsize=(9,4),sharey=True); stats=[]
    for ax,s in zip(axes,['scal','brule']):
        train=master.loc[master.Field!=s,'SWD_mm']; test=master.loc[master.Field==s,'SWD_mm']
        for y,label,style in [(train,'Development','--'),(test,'Held-out','-')]:
            v=np.sort(y.to_numpy()); ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',label=label,linestyle=style)
            stats.append(dict(site=s,partition=label,n=len(v),mean=v.mean(),sd=v.std(ddof=1),p90=np.quantile(v,.9),p95=np.quantile(v,.95),above_100_pct=100*(v>100).mean()))
        ax.set_title(LABELS[s]); ax.set_xlabel('Reference SWD (mm)'); ax.legend(frameon=False)
    axes[0].set_ylabel('Empirical cumulative probability'); fig.tight_layout(); save(fig,'Figure_S_LOSO_SWD_distribution')
    pd.DataFrame(stats).to_csv(OUT/'LOSO_SWD_distribution_statistics.csv',index=False)
    pretty(sel[['site','framework','model']+MET]).to_csv(OUT/'Figure_6_data.csv',index=False)
    print('CV-selected LOSO metrics:\n',pretty(sel[['site','framework','model']+MET]).round(3).to_string(index=False))
    print('Mean paired RMSE reduction:',red.m2_to_m3_pct.mean()); print('Saved:',OUT)

if __name__=='__main__': main()
