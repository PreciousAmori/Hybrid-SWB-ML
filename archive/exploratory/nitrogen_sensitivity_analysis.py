"""Fixed-hyperparameter RF sensitivity to three missing Brule 2016 N rates."""
from pathlib import Path
import os
import time
import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
READY = Path(os.getenv('READY_DIR', ROOT / 'data/processed/ml_ready_hybrid'))
OUT = ROOT / 'results/nitrogen_sensitivity'
PLOTS = {'B08', 'B28', 'B29'}
N = 'N_kg_ha'

def main():
    baseline = joblib.load(ROOT / 'models/RF_full_hybrid_tuned.joblib')
    splits = {}
    audit = []
    for split, expected in [('train',29962), ('calibration',4294), ('test_internal',8614), ('test_external',2900)]:
        x = pd.read_parquet(READY / ('X_train_raw.parquet' if split == 'train' else f'X_{split}.parquet'))
        y = pd.read_parquet(READY / f'y_{split}.parquet')['SWD_obs'].to_numpy()
        k = pd.read_parquet(READY / f'keys_{split}.parquet').reset_index(drop=True)
        x = x.reset_index(drop=True)
        assert len(x) == len(y) == len(k) == expected, f'Unexpected partition size: {split}'
        assert x.shape[1] == 55 and list(x.columns) == list(baseline.feature_names_in_)
        assert not k.duplicated(['site_id','year','plot_id','date']).any()
        mask = (k.site_id.str.lower().eq('brule') & k.year.eq(2016) & k.plot_id.isin(PLOTS)).to_numpy(dtype=bool)
        if split == 'train':
            assert np.array_equal(mask, x[N].isna().to_numpy()) and mask.sum() == 282
        else:
            assert not x[N].isna().any()
        splits[split] = (x,y,k,mask)
        audit.append(dict(split=split, records=len(x), affected=int(mask.sum())))
    assert sum(a['affected'] for a in audit) == 423
    assert audit[-1]['affected'] == 0
    xtrain,ytrain,_,masktrain = splits['train']
    median = float(xtrain[N].median())
    assert np.isclose(median,189.9), f'Unexpected training N median: {median}'
    for split,(x,y,k,mask) in splits.items():
        if split != 'train':
            assert np.allclose(x.loc[mask,N], median)
    # Verify original predictions before fitting alternatives.
    basepred = {}
    for split,(x,y,k,mask) in splits.items():
        if split == 'train': continue
        label = split.replace('test_','')
        saved = pd.read_csv(ROOT / f'results/preds_model_eval/preds_{label}_full_hybrid_RF.csv', dtype={'plot_id':str})
        for col in ['site_id','plot_id','year','date']:
            a,b = k[col],saved[col]
            if col == 'date': a,b = pd.to_datetime(a),pd.to_datetime(b)
            assert np.array_equal(a.astype(str),b.astype(str)), f'Key mismatch {split}: {col}'
        assert np.allclose(y,saved.y_true,rtol=0,atol=1e-8)
        p = baseline.predict(x)
        assert np.allclose(p,saved.y_pred,rtol=0,atol=1e-6), f'Baseline mismatch: {split}'
        basepred[split] = p
    OUT.mkdir(parents=True,exist_ok=True)
    pd.DataFrame(audit).to_csv(OUT/'nitrogen_imputation_audit.csv',index=False)
    rows, differences = [], []
    for scenario,rate in [('S1_baseline',None),('S2_site_231',231.0),('S3_zero',0.0)]:
        start=time.perf_counter()
        if rate is None: model=baseline
        else:
            model=clone(baseline)
            xt=xtrain.copy(); xt.loc[masktrain,N]=rate
            model.fit(xt,ytrain)
        for split,(x,y,k,mask) in splits.items():
            if split=='train': continue
            xx=x.copy()
            if rate is not None: xx.loc[mask,N]=rate
            p=basepred[split] if rate is None else model.predict(xx)
            delta=p-basepred[split]
            for scope,sel in [('all',np.ones(len(y),dtype=bool)),('affected',mask),('unaffected',~mask)]:
                if not sel.any(): continue
                yy,pp,dd=y[sel],p[sel],delta[sel]
                rows.append(dict(scenario=scenario,split=split,scope=scope,n=len(yy),rmse=np.sqrt(mean_squared_error(yy,pp)),mae=mean_absolute_error(yy,pp),r2=r2_score(yy,pp) if len(yy)>1 and np.ptp(yy)>0 else np.nan,bias=np.mean(yy-pp)))
                differences.append(dict(scenario=scenario,split=split,scope=scope,n=len(dd),mean_absolute_difference=np.mean(abs(dd)),rmse_difference=np.sqrt(np.mean(dd**2)),mean_signed_difference=np.mean(dd),p95_absolute_difference=np.quantile(abs(dd),.95),max_absolute_difference=np.max(abs(dd))))
            result=k.copy(); result['affected']=mask; result['y_true']=y; result['y_pred']=p; result['baseline_pred']=basepred[split]; result['prediction_difference']=delta
            result.to_csv(OUT/f'predictions_{scenario}_{split}.csv',index=False)
        print(f'{scenario} completed in {(time.perf_counter()-start)/60:.2f} min',flush=True)
    perf=pd.DataFrame(rows); diff=pd.DataFrame(differences)
    perf.to_csv(OUT/'nitrogen_sensitivity_performance.csv',index=False)
    diff.to_csv(OUT/'prediction_difference_summary.csv',index=False)
    overall=perf[perf.scope.eq('all')]
    ax=overall.pivot(index='split',columns='scenario',values='rmse').plot.bar(figsize=(9,5),rot=0)
    ax.set_ylabel('RMSE (mm)'); ax.set_xlabel('Evaluation partition'); ax.legend(title='Nitrogen scenario'); ax.figure.tight_layout(); ax.figure.savefig(OUT/'nitrogen_sensitivity_comparison.png',dpi=300); plt.close(ax.figure)
    print(overall.to_string(index=False)); print('\nPrediction differences:\n',diff.to_string(index=False)); print('\nSaved:',OUT)

if __name__=='__main__': main()
