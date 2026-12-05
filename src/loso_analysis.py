"""Verify and consolidate LOSO predictions; no fitting or model modification."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results/loso'
READY = Path(os.getenv('LOSO_ANALYSIS_READY', ROOT / 'data/processed/ml_ready_loso'))
MASTER = ROOT / 'data/TRAINING_MASTER_FINAL.parquet'
PREDS = OUT / 'preds_model_eval'
SITES = ['brule', 'irt', 'vri', 'northplatte', 'scal']
LABELS = ['Brule', 'IRT', 'VRI', 'North Platte', 'SCAL']
COUNTS = dict(zip(SITES, [9199, 7584, 14000, 12087, 2900]))
MODELS = ['RF', 'GB', 'XGB']
KEYS = ['site_id', 'year', 'plot_id', 'date']
METRICS = ['rmse', 'mae', 'r2', 'bias_y_minus_yhat']


def indexed(df):
    df = df.copy()
    df['site_id'] = df.site_id.astype('string').str.strip().str.lower()
    df['plot_id'] = df.plot_id.astype('string').str.strip()
    df['year'] = pd.to_numeric(df.year, errors='raise').astype('Int64')
    df['date'] = pd.to_datetime(df.date, errors='raise').dt.floor('D')
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate keys')
    return df.set_index(KEYS).sort_index()


def aligned(a, b, label):
    if not a.index.equals(b.index):
        raise ValueError(f'{label}: key mismatch')
    np.testing.assert_allclose(a.y_true, b.y_true, rtol=0, atol=1e-8, err_msg=label)


def metrics(df):
    y, p = df.y_true.to_numpy(float), df.y_pred.to_numpy(float)
    if not np.isfinite(np.column_stack([y, p])).all():
        raise ValueError('Nonfinite reference or prediction')
    return dict(rmse=np.sqrt(mean_squared_error(y,p)), mae=mean_absolute_error(y,p),
                r2=r2_score(y,p), bias_y_minus_yhat=np.mean(y-p))


def save_fig(fig, name):
    for ext in ['png','pdf']:
        fig.savefig(OUT / 'figures' / f'{name}.{ext}', dpi=300, bbox_inches='tight')
    plt.close(fig)


def figures(table, reduction):
    plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False})
    for metric, ylabel, name in [('rmse','RMSE (mm)','rmse'),('r2','R²','r2'),
                                 ('bias_y_minus_yhat','Bias (reference − prediction, mm)','bias')]:
        fig, axes = plt.subplots(1,3,figsize=(12,4),sharey=True)
        x = np.arange(len(SITES))
        for ax, model in zip(axes, MODELS):
            for offset, mode, color, label in [(-.25,'mechanistic','#A6A6A6','M1: SWB'),(0,'pure','#7296B8','M2: Pure ML'),(.25,'hybrid','#27866C','M3: Hybrid')]:
                subset = table[(table.framework==mode)&(table.model==('SWB' if mode=='mechanistic' else model))].set_index('site')
                ax.bar(x+offset,subset.loc[SITES,metric],width=.24,color=color,label=label)
            ax.set_title(model); ax.set_xticks(x,LABELS,rotation=35,ha='right'); ax.axhline(0,color='black',lw=.7)
        axes[0].set_ylabel(ylabel)
        fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False)
        fig.tight_layout(rect=[0,0,1,.89]); save_fig(fig,f'loso_{name}_comparison')
    a = reduction.pivot(index='site',columns='model',values='m2_to_m3_pct').loc[SITES,MODELS].to_numpy()
    fig,ax=plt.subplots(figsize=(6,4)); lim=max(abs(a).max(),1)
    im=ax.imshow(a,cmap='RdYlGn',vmin=-lim,vmax=lim,aspect='auto')
    ax.set_xticks(range(3),MODELS); ax.set_yticks(range(5),LABELS)
    for i in range(5):
        for j in range(3): ax.text(j,i,f'{a[i,j]:.1f}%',ha='center',va='center')
    fig.colorbar(im,ax=ax,label='RMSE reduction (%)'); save_fig(fig,'loso_improvement_heatmap')


def main():
    master = indexed(pd.read_parquet(MASTER).rename(columns={'Field':'site_id','Year_from_name':'year','Plot_ID':'plot_id','Date':'date','SWD_mm':'y_true','SWD_mech_mm':'y_pred'})[KEYS+['y_true','y_pred']])
    if len(master)!=sum(COUNTS.values()) or set(master.index.get_level_values('site_id'))!=set(SITES):
        raise ValueError('Unexpected master cohort')
    rows, selected, predictions, baseline = [], [], {}, {}
    for site in SITES:
        ref=master.loc[master.index.get_level_values('site_id')==site]
        n=COUNTS[site]
        if len(ref)!=n: raise ValueError(f'{site}: unexpected count')
        baseline[site]=ref
        rows.append(dict(site=site,framework='mechanistic',model='SWB',n_test_external=n,**metrics(ref)))
        for mode in ['pure','hybrid']:
            stem=f'full_loso_{site}_{mode}'
            summary=pd.read_csv(OUT/f'{stem}.csv')
            if len(summary)!=3 or set(summary.model)!=set(MODELS): raise ValueError(f'{stem}: model set mismatch')
            folder=READY/site/mode
            keys=pd.read_parquet(folder/'keys_test_external.parquet')
            target=pd.read_parquet(folder/'y_test_external.parquet')['SWD_obs']
            expected=indexed(keys.assign(y_true=target.to_numpy()))
            aligned(ref,expected,stem)
            for _,r in summary.iterrows():
                model=r.model
                if (r.n_train!=len(master)-n or r.n_test_external!=n or r.n_test_internal!=0 or r.n_iter!=10 or r.n_features!=(55 if mode=='hybrid' else 51)):
                    raise ValueError(f'{stem}/{model}: unexpected training configuration')
                if not np.isfinite(r.cv_rmse_mean): raise ValueError('Nonfinite CV score')
                if not Path(r.model_path).is_file(): raise FileNotFoundError(r.model_path)
                pred=indexed(pd.read_csv(PREDS/f'preds_external_{stem}_{model}.csv',dtype={'plot_id':'string'}))[['y_true','y_pred']]
                aligned(expected,pred,f'{stem}/{model}')
                met=metrics(pred)
                for k,v in met.items(): np.testing.assert_allclose(v,r[f'external_{k}'],rtol=1e-7,atol=1e-8,err_msg=f'{stem}/{model}/{k}')
                predictions[site,mode,model]=pred
                rows.append(dict(site=site,framework=mode,model=model,n_test_external=n,n_train=int(r.n_train),n_iter=int(r.n_iter),n_features=int(r.n_features),cv_rmse_mean=r.cv_rmse_mean,cv_rmse_std=r.cv_rmse_std,cv_r2_mean=r.cv_r2_mean,cv_r2_std=r.cv_r2_std,**met))
            best=summary.sort_values(['cv_rmse_mean','model']).iloc[0]
            selected.append(dict(site=site,framework=mode,model=best.model,cv_rmse_mean=best.cv_rmse_mean,n_test_external=n,**metrics(predictions[site,mode,best.model])))
        print(f'{site}: verified six ML models and SWB on {n:,} identical records',flush=True)
    table=pd.DataFrame(rows); chosen=pd.DataFrame(selected)
    reductions=[]
    for site in SITES:
        m1=metrics(baseline[site])['rmse']
        for model in MODELS:
            m2=metrics(predictions[site,'pure',model])['rmse']; m3=metrics(predictions[site,'hybrid',model])['rmse']
            row=dict(site=site,model=model,m1_rmse=m1,m2_rmse=m2,m3_rmse=m3)
            for label,a,b in [('m1_to_m2',m1,m2),('m1_to_m3',m1,m3),('m2_to_m3',m2,m3)]:
                row[label+'_mm']=a-b; row[label+'_pct']=100*(a-b)/a if a else np.nan
            reductions.append(row)
    reduction=pd.DataFrame(reductions)
    pooled=[]
    def pool(mode,model,frames):
        p=pd.concat(frames).sort_index(); aligned(master,p,f'pooled {mode}/{model}')
        pooled.append(dict(framework=mode,model=model,n_test_external=len(p),**metrics(p)))
    pool('mechanistic','SWB',list(baseline.values()))
    for mode in ['pure','hybrid']:
        for model in MODELS: pool(mode,model,[predictions[s,mode,model] for s in SITES])
        pool(mode,'CV-selected',[predictions[s,mode,chosen.loc[(chosen.site==s)&(chosen.framework==mode),'model'].iloc[0]] for s in SITES])
    def aggregate(group):
        result=table.groupby(group,sort=False)[METRICS].agg(['mean','std','count'])
        result.columns=['_'.join(c) for c in result.columns]
        return result.reset_index()
    outputs={'loso_performance_summary':table,'loso_mechanistic_baseline':table[table.framework=='mechanistic'],
             'loso_rmse_reduction':reduction,'loso_site_summary':aggregate(['site','framework']),
             'loso_algorithm_summary':aggregate(['framework','model']),
             'loso_pooled_performance':pd.DataFrame(pooled),'loso_cv_selected_models':chosen}
    (OUT/'figures').mkdir(parents=True,exist_ok=True)
    for name,df in outputs.items(): df.to_csv(OUT/f'{name}.csv',index=False)
    for site,df in baseline.items(): df.reset_index().to_csv(PREDS/f'preds_external_full_loso_{site}_mechanistic_SWB.csv',index=False)
    figures(table,reduction)
    print('\nSite mean RMSE (mm):\n',table.groupby(['site','framework']).rmse.mean().unstack().round(3).to_string())
    print('\nMean paired RMSE reduction (%):\n',reduction.groupby('site').m2_to_m3_pct.mean().round(3).to_string())
    print(f'Overall mean paired reduction: {reduction.m2_to_m3_pct.mean():.3f}%')
    print(f'Hybrid improvements: {(reduction.m2_to_m3_mm>0).sum()}/15')
    print('\nPooled metrics:\n',pd.DataFrame(pooled).round(3).to_string(index=False))
    print('\nLOSO ANALYSIS COMPLETE:',OUT)

if __name__=='__main__': main()
