"""Generate manuscript tables and figures from final saved results; no fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from docx import Document
from docx.shared import Inches, Pt
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
ROOT=Path(os.getenv('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
RESULTS=ROOT/'results'; OUT=RESULTS/'manuscript'; READY=Path(os.getenv('READY_DIR',ROOT/'data/processed/ml_ready_hybrid'))
KEYS=['site_id','year','plot_id','date']; SPLITS=['internal','external']; CONFIGS=[('M1','mechanistic',['SWB']),('M2','pure',['RF','XGB','GB']),('M3','hybrid',['RF','XGB','GB'])]
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def check(a,b,msg):
    np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-6,err_msg=msg)
def metrics(y,p):
    return dict(r2=r2_score(y,p),rmse=np.sqrt(mean_squared_error(y,p)),mae=mean_absolute_error(y,p),bias_y_minus_yhat=np.mean(y-p))
def read_pred(tag,model,split):
    f=RESULTS/'preds_model_eval'/f'preds_{split}_full_{tag}_{model}.csv'
    d=pd.read_csv(f,dtype={'site_id':str,'plot_id':str}); d['date']=pd.to_datetime(d.date,errors='raise').dt.normalize(); d['year']=pd.to_numeric(d.year,errors='raise').astype(int)
    if d[KEYS].isna().any().any() or d.duplicated(KEYS).any() or not np.isfinite(d[['y_true','y_pred']]).all().all(): raise ValueError(f'Invalid records: {f}')
    return d.set_index(KEYS).sort_index()
def save(fig,name):
    for ext in ['png','pdf']: fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def word(name,caption,headers,rows,note,groups=None):
    doc=Document(); sec=doc.sections[0]; sec.page_width=Inches(11); sec.page_height=Inches(8.5); sec.left_margin=sec.right_margin=Inches(.65)
    style=doc.styles['Normal']; style.font.name='Times New Roman'; style.font.size=Pt(10); style.paragraph_format.space_after=Pt(3)
    doc.add_paragraph(caption); t=doc.add_table(rows=1 if groups is None else 2,cols=len(headers)); t.autofit=False
    for c in t.columns: c.width=Inches(9.7/len(headers))
    if groups:
        for start,end,label in groups:
            cell=t.cell(0,start); cell=cell.merge(t.cell(0,end)) if end>start else cell; cell.text=label
    for c,h in zip(t.rows[-1].cells,headers): c.text=h
    for vals in rows:
        for c,v in zip(t.add_row().cells,vals): c.text=str(v)
    for i,row in enumerate(t.rows):
        for j,c in enumerate(row.cells):
            for p in c.paragraphs:
                p.alignment=0 if j==0 else 1
                for r in p.runs:r.bold=i<(2 if groups else 1)
        if i in [0,(1 if groups else 0),len(t.rows)-1]:
            for c in row.cells:
                pr=c._tc.get_or_add_tcPr(); borders=OxmlElement('w:tcBorders'); edge=OxmlElement('w:bottom'); edge.set(qn('w:val'),'single'); edge.set(qn('w:sz'),'6'); edge.set(qn('w:color'),'444444'); borders.append(edge); pr.append(borders)
    doc.add_paragraph(note); doc.save(OUT/f'{name}.docx')
def main():
    pred={}; refs={}; rows=[]; cv=[]
    for framework,tag,models in CONFIGS:
        s=pd.read_csv(RESULTS/f'full_{tag}.csv').set_index('model')
        if not s.index.is_unique or set(s.index)!=set(models):raise ValueError(f'Unexpected summary: {tag}')
        for m in models:
            row={'configuration':framework,'model':m}
            if framework!='M1':
                a=s.loc[m]; assert int(a.n_iter)==10 and int(a.n_features)==(51 if framework=='M2' else 55)
                cv.append(dict(configuration=framework,model=m,predictors=int(a.n_features),**{k:float(a[k]) for k in ['cv_rmse_mean','cv_rmse_std','cv_r2_mean','cv_r2_std']}))
            for split,n in [('internal',8614),('external',2900)]:
                d=read_pred(tag,m,split); assert len(d)==n
                if split not in refs:refs[split]=d.y_true
                assert d.index.equals(refs[split].index); check(d.y_true,refs[split],f'{tag}/{m}/{split} targets')
                if split=='external':assert set(d.index.get_level_values('site_id').str.lower())=={'scal'}
                pred[framework,m,split]=d
                for k,v in metrics(d.y_true,d.y_pred).items():
                    col=f'{split}_{k}'; check(v,s.loc[m,col],col); row[col]=v
            rows.append(row)
    cv=pd.DataFrame(cv); perf=pd.DataFrame(rows)
    selected=[('M1','SWB')]+[(f,cv.loc[cv.configuration.eq(f)].sort_values('cv_rmse_mean').iloc[0].model) for f in ['M2','M3']]
    assert selected==[('M1','SWB'),('M2','XGB'),('M3','RF')],selected
    targets={}
    for name,n in [('train',29962),('calibration',4294),('test_internal',8614),('test_external',2900)]:
        y=pd.read_parquet(READY/f'y_{name}.parquet')['SWD_obs'].to_numpy(float); assert len(y)==n and np.isfinite(y).all(); targets[name]=y
        if name.startswith('test_'):
            k=pd.read_parquet(READY/f'keys_{name}.parquet'); k['date']=pd.to_datetime(k.date).dt.normalize(); k['year']=k.year.astype(int); k['plot_id']=k.plot_id.astype(str); k['site_id']=k.site_id.astype(str); k['y']=y; a=k.set_index(KEYS).sort_index().y; ref=refs[name[5:]]; assert a.index.equals(ref.index); check(a,ref,name)
    OUT.mkdir(parents=True,exist_ok=True)
    cv.to_csv(OUT/'Table_4.csv',index=False,encoding='utf-8-sig'); perf.to_csv(OUT/'Table_5.csv',index=False,encoding='utf-8-sig')
    word('Table_4','Table 4. Cross-validated performance of pure ML and hybrid mechanistic–ML models.', ['Configuration','Predictors','Model','CV RMSE (mm)','CV R²'],[[r.configuration,r.predictors,r.model,f'{r.cv_rmse_mean:.2f} ± {r.cv_rmse_std:.2f}',f'{r.cv_r2_mean:.3f} ± {r.cv_r2_std:.3f}'] for r in cv.itertuples()], 'Values are mean ± standard deviation across five GroupKFold splits. M2 = pure ML; M3 = hybrid mechanistic–ML.')
    word('Table_5','Table 5. Internal and independent external evaluation of the three modeling configurations.', ['Configuration','Model']+['R²','RMSE','MAE','Bias']*2,[[r.configuration,r.model]+[f'{getattr(r,f"{s}_{k}"):.{3 if k=="r2" else 2}f}' for s in SPLITS for k in ['r2','rmse','mae','bias_y_minus_yhat']] for r in perf.itertuples()], 'RMSE, MAE and bias in mm. Bias = reference minus prediction. M1 = standalone SWB; M2 = pure ML; M3 = hybrid ML.',[(0,1,''),(2,5,'Internal (n = 8,614)'),(6,9,'External (n = 2,900)')])
    # Shared axis limits across both evaluation figures, preserving negative references.
    allvals=np.concatenate([pred[f,m,s][['y_true','y_pred']].to_numpy().ravel() for f,m in selected for s in SPLITS]); lo=min(0,10*np.floor(allvals.min()/10)); hi=10*np.ceil(allvals.max()/10)
    labels=['M1: SWB','M2: XGB','M3: RF']
    for s,num in [('internal',3),('external',4)]:
        fig,axs=plt.subplots(1,3,figsize=(10.5,3.65),layout='constrained',sharex=True,sharey=True); hbs=[]
        for i,(ax,(f,m)) in enumerate(zip(axs,selected)):
            d=pred[f,m,s]; y=d.y_true.to_numpy(); p=d.y_pred.to_numpy(); hb=ax.hexbin(y,p,gridsize=40,extent=(lo,hi,lo,hi),mincnt=1,cmap='viridis'); hbs.append(hb); ax.plot([lo,hi],[lo,hi],color='black',lw=1); slope,intercept=np.polyfit(y,p,1); ax.plot([lo,hi],intercept+slope*np.array([lo,hi]),'--',color='#c34b28',lw=1); ax.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Reference SWD (mm)',title=f'({chr(97+i)}) {labels[i]}',aspect='equal'); z=metrics(y,p); ax.text(.04,.96,f"R² = {z['r2']:.3f}\nRMSE = {z['rmse']:.2f} mm",transform=ax.transAxes,va='top',fontsize=9,bbox=dict(facecolor='white',alpha=.85,edgecolor='none'))
        vmax=max(h.get_array().max() for h in hbs)
        for h in hbs:h.set_norm(LogNorm(vmin=1,vmax=max(2,vmax)))
        axs[0].set_ylabel('Predicted SWD (mm)'); fig.colorbar(hbs[-1],ax=axs,label='Observation count',shrink=.78); save(fig,f'Figure_{num}')
    fig,axs=plt.subplots(1,3,figsize=(10.5,3.6),layout='constrained',sharex=True,sharey=True); hbs=[]; residual=[]
    extent_y=np.concatenate([(pred[f,m,'external'].y_true-pred[f,m,'external'].y_pred).to_numpy() for f,m in selected]); lim=10*np.ceil(np.abs(extent_y).max()/10)
    for i,(ax,(f,m)) in enumerate(zip(axs,selected)):
        d=pred[f,m,'external']; y=d.y_true.to_numpy(); p=d.y_pred.to_numpy(); e=y-p; hb=ax.hexbin(y,e,gridsize=40,extent=(lo,hi,-lim,lim),mincnt=1,cmap='viridis'); hbs.append(hb); ax.axhline(0,ls='--',color='black',lw=1); bins=pd.cut(y,np.arange(lo,hi+10,10),include_lowest=True); b=pd.DataFrame({'y':y,'e':e,'bin':bins}).groupby('bin',observed=True).mean(); ax.plot(b.y,b.e,color='#c34b28',lw=1.6); ax.set(xlim=(lo,hi),ylim=(-lim,lim),xlabel='Reference SWD (mm)',title=f'({chr(97+i)}) {labels[i]}')
        for cat,mask in [('Low',y<=50),('Moderate',(y>50)&(y<=100)),('High',y>100)]:
            residual.append(dict(configuration=f,model=m,category=cat,n=int(mask.sum()),rmse=np.sqrt(np.mean(e[mask]**2)),mae=np.mean(abs(e[mask])),bias=np.mean(e[mask]),residual_sd=np.std(e[mask],ddof=1)))
    vmax=max(h.get_array().max() for h in hbs)
    for h in hbs:h.set_norm(LogNorm(vmin=1,vmax=max(2,vmax)))
    axs[0].set_ylabel('Residual (mm)'); fig.colorbar(hbs[-1],ax=axs,label='Observation count',shrink=.78); save(fig,'Figure_5')
    rd=pd.DataFrame(residual); rd.to_csv(OUT/'Residual_statistics.csv',index=False,encoding='utf-8-sig'); word('Residual_statistics','Supplementary table. External residual statistics by reference SWD category.',list(rd.columns),[[r.configuration,r.model,r.category,r.n,*[f'{getattr(r,k):.2f}' for k in ['rmse','mae','bias','residual_sd']]] for r in rd.itertuples()],'All error metrics in mm. Low ≤50; moderate >50 to ≤100; high >100 mm. Residual SD uses sample standard deviation.')
    stats=[]; fig,ax=plt.subplots(figsize=(7,4),layout='constrained'); edges=np.arange(10*np.floor(min(y.min() for y in targets.values())/10),10*np.ceil(max(y.max() for y in targets.values())/10)+10,10)
    for name,y in targets.items():
        stats.append(dict(partition=name,n=len(y),mean=y.mean(),sd=y.std(ddof=1),median=np.median(y),p95=np.quantile(y,.95),high_swd_pct=100*np.mean(y>100))); ax.hist(y,bins=edges,weights=np.ones(len(y))*100/len(y),histtype='step',linewidth=1.5,label=name.replace('test_','').capitalize())
    ax.axvline(100,color='gray',ls='--'); ax.set(xlabel='Reference SWD (mm)',ylabel='Observations per bin (%)'); ax.legend(frameon=False); save(fig,'Figure_SWD_distribution'); pd.DataFrame(stats).to_csv(OUT/'SWD_distribution_statistics.csv',index=False,encoding='utf-8-sig')
    print(cv.to_string(index=False)); print(perf.to_string(index=False)); print(rd.to_string(index=False)); print(pd.DataFrame(stats).to_string(index=False)); print('Saved:',OUT)
if __name__=='__main__':main()
