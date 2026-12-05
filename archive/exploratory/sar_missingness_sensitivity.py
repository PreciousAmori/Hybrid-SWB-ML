"""Compare global median, native NaN routing and causal local median, fixed hybrid RF/XGB.
Run after the original full_hybrid training. No original artifacts are modified.
"""
from pathlib import Path
import os, json, time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
READY = Path(os.getenv('READY_DIR', ROOT/'data/processed/ml_ready_hybrid'))
OUT = ROOT/'results/sar_missingness_sensitivity_v2'
KEYS = ['site_id','year','plot_id','date']
SAR = ['VV_median_dB','VH_median_dB','VV_median_last_dB','VH_median_last_dB',
       'VVVH_last_dB','dVV_median_obs_dB','dVH_median_obs_dB','SAR_days_since']
SIZES = {'train':29962,'calibration':4294,'test_internal':8614,'test_external':2900}

def require(ok, msg):
    if not ok: raise ValueError(msg)

def normalize(k):
    k = k.copy()
    k['site_id'] = k.site_id.astype('string').str.strip().str.lower()
    k['plot_id'] = k.plot_id.astype('string').str.strip()
    k['year'] = pd.to_numeric(k.year).astype('int64')
    k['date'] = pd.to_datetime(k.date).dt.floor('D')
    return k

def equal(a,b,msg,tol=1e-8):
    require(np.allclose(np.asarray(a,dtype=float),np.asarray(b,dtype=float),rtol=0,atol=tol,equal_nan=True),msg)

def historical_local(k, native, fallback):
    """Use strictly earlier valid values within each plot-year, never targets.
    History is restricted to records in this partition (whole plot-years).
    Repeated carry-forward values are daily feature states, not new acquisitions.
    """
    local = native.copy()
    audit = []
    for group, indices in k.groupby(['site_id','year','plot_id']).groups.items():
        ix = k.loc[indices].sort_values('date').index
        for c in SAR:
            v = native.loc[ix,c]
            hist = v.shift(1).expanding(min_periods=1).median()
            missing = v.isna()
            local.loc[ix,c] = v.fillna(hist).fillna(fallback[c]).to_numpy()
            audit.append(dict(site_id=group[0],year=group[1],plot_id=group[2],predictor=c,
                              missing=int(missing.sum()),historical_fills=int((missing & hist.notna()).sum()),
                              fallback_fills=int((missing & hist.isna()).sum())))
    require(not local.isna().any().any(),'Local imputation left missing values')
    return local,audit

def main():
    meta=json.loads((READY/'preprocessing_meta.json').read_text())
    master_path=Path(os.getenv('SAR_MASTER_FILE', ROOT/'data/TRAINING_MERGED_grouped_intersection_revised_dap_corrected.parquet'))
    print('Master:',master_path,'\nReady:',READY,flush=True)
    require(meta['use_mech_features'] and meta['n_features']==55,'Expected full hybrid data')
    master=pd.read_parquet(master_path).rename(columns={'Field':'site_id','Year_from_name':'year','Plot_ID':'plot_id','Date':'date','SWD_mm':'SWD_obs'})
    master=normalize(master)
    require(len(master)==45770 and not master.duplicated(KEYS).any(),'Unexpected master keys')
    master=master.set_index(KEYS)
    splits={}; audit=[]; allkeys=[]; local_audit=[]
    rawtrain=pd.read_parquet(READY/'X_train_raw.parquet')
    cols=list(rawtrain.columns)
    require(len(cols)==55 and set(SAR+['SAR_obs']).issubset(cols),'Missing expected predictors')
    for split,n in SIZES.items():
        k=normalize(pd.read_parquet(READY/f'keys_{split}.parquet'))
        x=pd.read_parquet(READY/f'X_{split}.parquet')[cols]
        y=pd.read_parquet(READY/f'y_{split}.parquet')['SWD_obs'].to_numpy()
        require(len(k)==len(x)==len(y)==n and not k.duplicated(KEYS).any(),f'Invalid partition {split}')
        idx=pd.MultiIndex.from_frame(k[KEYS]); allkeys.extend(idx.tolist())
        require(idx.isin(master.index).all(),f'Unmatched master keys {split}')
        m=master.loc[idx].reset_index(drop=True)
        equal(y,m.SWD_obs,f'Target mismatch {split}')
        equal(x.DAP,m.DAP,f'DAP mismatch {split}')
        equal(x.SAR_obs,m.SAR_obs,f'SAR indicator mismatch {split}')
        native=x.copy()
        for c in SAR:
            mask=m[c].isna().to_numpy()
            equal(x.loc[~mask,c],m.loc[~mask,c],f'Observed SAR mismatch {split}/{c}')
            equal(x.loc[mask,c],np.full(mask.sum(),rawtrain[c].median()),f'Unexpected imputation {split}/{c}')
            native[c]=m[c].to_numpy(dtype=float)
            if split=='train': equal(native[c],rawtrain[c],f'Raw train mismatch {c}')
            for site, g in k.groupby(['site_id','year']).groups.items():
                audit.append(dict(split=split,site_id=site[0],year=site[1],predictor=c,n=len(g),missing=int(mask[np.asarray(g)].sum()),missing_pct=100*mask[np.asarray(g)].mean()))
        require(not native.drop(columns=SAR).isna().any().any(),f'Unexpected non-SAR missingness {split}')
        local, counts = historical_local(k,native,rawtrain[SAR].median())
        local_audit.extend(dict(split=split,**r) for r in counts)
        splits[split]=(k,x,native,local,y)
    require(len(set(allkeys))==len(master)==len(allkeys),'Partitions do not cover master uniquely')
    groups=[set(map(tuple,v[0][KEYS[:3]].to_numpy())) for v in splits.values()]
    require(sum(map(len,groups))==len(set.union(*groups)),'Plot-year groups overlap partitions')
    # Preflight both saved models and reproduce baseline predictions before refitting.
    models={}; base={}; baseline_audit=[]
    for alg in ['RF','XGB']:
        pipe=joblib.load(ROOT/f'models/{alg}_full_hybrid_tuned.joblib')
        require(list(pipe.feature_names_in_)==cols,'Feature order mismatch')
        equal(pipe.named_steps['imputer'].statistics_,rawtrain.median().to_numpy(),'Training median mismatch')
        equal(pipe.named_steps['imputer'].transform(rawtrain),splits['train'][1],'Training matrix mismatch')
        estimator=clone(pipe.named_steps['model'])
        # Tiny fit checks native NaN compatibility without altering the final estimator.
        probe=clone(estimator).set_params(n_estimators=2)
        try:
            probe.fit(np.array([[0.,np.nan],[1.,2.],[2.,3.],[3.,np.nan]]),[0.,1.,2.,3.]); probe.predict([[1.,np.nan]])
        except Exception as e:
            raise RuntimeError(f'{alg} installed version/configuration does not support native NaN; do not silently substitute an algorithm.') from e
        models[alg]=(pipe,estimator)
        for split,(k,x,native,local,y) in splits.items():
            if split=='train': continue
            saved=normalize(pd.read_csv(ROOT/f'results/preds_model_eval/preds_{split.replace("test_","")}_full_hybrid_{alg}.csv',dtype={'plot_id':str}))
            require(k[KEYS].reset_index(drop=True).equals(saved[KEYS].reset_index(drop=True)),f'Saved key mismatch {alg}/{split}')
            equal(y,saved.y_true,'Saved target mismatch')
            p=pipe.predict(x)
            reference=saved.y_pred.to_numpy(dtype=float)
            delta=np.abs(np.asarray(p,dtype=float)-reference)
            tol=1e-4 if alg=='XGB' else 1e-6
            print(f'Baseline {alg}/{split}: max abs difference={delta.max():.9g} mm; mean={delta.mean():.9g} mm; tolerance={tol}',flush=True)
            baseline_audit.append(dict(model=alg,split=split,max_abs_difference=delta.max(),mean_abs_difference=delta.mean(),tolerance=tol))
            require(np.isfinite(delta).all() and delta.max()<=tol,f'Baseline mismatch {alg}/{split}: max difference={delta.max():.9g} mm exceeds {tol}; investigate model/data consistency.')
            base[alg,split]=p
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(baseline_audit).to_csv(OUT/'baseline_verification.csv',index=False)
    pd.DataFrame(audit).to_csv(OUT/'sar_missingness_audit.csv',index=False)
    pd.DataFrame(local_audit).to_csv(OUT/'historical_imputation_audit.csv',index=False)
    rows=[]; diffs=[]
    for alg,(pipe,estimator) in models.items():
        start=time.perf_counter()
        print(f'Fitting {alg} with native SAR NaN...',flush=True)
        estimator.fit(splits['train'][2],splits['train'][4])
        print(f'Fitting {alg} with historical local SAR median...',flush=True)
        local_model=clone(estimator).fit(splits['train'][3],splits['train'][4])
        for split,(k,x,native,local,y) in splits.items():
            if split=='train': continue
            b=base[alg,split]; p=estimator.predict(native)
            q=local_model.predict(local)
            require(np.isfinite(p).all() and np.isfinite(q).all(),f'Nonfinite predictions {alg}/{split}')
            obs=x.SAR_obs.to_numpy()==1
            scopes={'all':np.ones(len(y),bool),'acquisition':obs,'non_acquisition':~obs}
            for scope,mask in scopes.items():
                if not mask.any(): continue
                yy=y[mask]; dd=(p-b)[mask]
                for scenario,pred in [('S1_median',b),('S2_native_nan',p),('S3_historical_local',q)]:
                    pp=pred[mask]
                    rows.append(dict(model=alg,split=split,scope=scope,scenario=scenario,n=len(yy),rmse=np.sqrt(mean_squared_error(yy,pp)),mae=mean_absolute_error(yy,pp),r2=r2_score(yy,pp) if len(yy)>1 and np.ptp(yy)>0 else np.nan,bias=np.mean(yy-pp)))
                for scenario,pred in [('S2_native_nan',p),('S3_historical_local',q)]:
                    dd=(pred-b)[mask]
                    diffs.append(dict(model=alg,split=split,scope=scope,scenario=scenario,n=len(dd),mean_absolute_difference=np.mean(abs(dd)),mean_signed_difference=np.mean(dd),p95_absolute_difference=np.quantile(abs(dd),.95),max_absolute_difference=np.max(abs(dd))))
            result=k.copy(); result['SAR_obs']=x.SAR_obs; result['y_true']=y; result['baseline_pred']=b; result['native_nan_pred']=p; result['prediction_difference']=p-b; result['historical_local_pred']=q; result['historical_prediction_difference']=q-b
            result.to_csv(OUT/f'predictions_{alg}_{split}.csv',index=False)
        print(f'{alg} completed in {(time.perf_counter()-start)/60:.2f} min',flush=True)
    perf=pd.DataFrame(rows); perf.to_csv(OUT/'sar_missingness_performance.csv',index=False)
    pd.DataFrame(diffs).to_csv(OUT/'prediction_difference_summary.csv',index=False)
    overall=perf[perf.scope=='all']; comparison=overall.pivot(index=['model','split'],columns='scenario',values='rmse')
    comparison['native_rmse_change_pct']=100*(comparison.S2_native_nan/comparison.S1_median-1)
    comparison['historical_rmse_change_pct']=100*(comparison.S3_historical_local/comparison.S1_median-1)
    comparison.to_csv(OUT/'sar_rmse_comparison.csv')
    ax=comparison[['S1_median','S2_native_nan','S3_historical_local']].plot.bar(figsize=(10,5),rot=25)
    ax.set_ylabel('RMSE (mm)'); ax.set_xlabel('Model / evaluation partition'); ax.figure.tight_layout(); ax.figure.savefig(OUT/'sar_missingness_comparison.png',dpi=300); plt.close(ax.figure)
    print(overall.to_string(index=False)); print(comparison.to_string()); print('Saved:',OUT)

if __name__=='__main__': main()
