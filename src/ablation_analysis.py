"""Verify paired predictions and summarize the M1/M2/M3 ablation."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
RESULTS = ROOT / 'results'
OUT = RESULTS / 'ablation'
KEYS = ['site_id', 'year', 'plot_id', 'date']
CONFIGS = [('M1', 'mechanistic', ['SWB']), ('M2', 'pure', ['RF','GB','XGB']),
           ('M3', 'hybrid', ['RF','GB','XGB'])]
SPLITS = ['internal', 'external']


def read_predictions(tag, model, split):
    path = RESULTS / 'preds_model_eval' / f'preds_{split}_full_{tag}_{model}.csv'
    df = pd.read_csv(path, dtype={'site_id':str, 'plot_id':str})
    df['date'] = pd.to_datetime(df['date'], errors='raise').dt.normalize()
    df['year'] = pd.to_numeric(df['year'], errors='raise').astype(int)
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError(f'Missing or duplicate keys: {path}')
    df = df.set_index(KEYS).sort_index()
    if not np.isfinite(df[['y_true','y_pred']].to_numpy(dtype=float)).all():
        raise ValueError(f'Nonfinite predictions or targets: {path}')
    return df


def metrics(df):
    y, p = df.y_true, df.y_pred
    return dict(r2=r2_score(y,p), rmse=np.sqrt(mean_squared_error(y,p)),
                mae=mean_absolute_error(y,p), bias_y_minus_yhat=np.mean(y-p))


def main():
    rows, reference = [], {}
    for framework, tag, models in CONFIGS:
        summary = pd.read_csv(RESULTS / f'full_{tag}.csv').set_index('model')
        if not summary.index.is_unique or set(summary.index) != set(models):
            raise ValueError(f'Unexpected models in {tag} summary')
        for model in models:
            row = dict(framework=framework, model=model)
            for split in ['calibration', *SPLITS]:
                df = read_predictions(tag, model, split)
                if split not in reference:
                    reference[split] = df.y_true
                ref = reference[split]
                if not df.index.equals(ref.index):
                    raise ValueError(f'Key mismatch: {tag}/{model}/{split}')
                np.testing.assert_allclose(df.y_true, ref, rtol=0, atol=1e-8)
                if split == 'calibration':
                    continue  # Reserved for uncertainty calibration.
                if len(df) != int(summary.loc[model, f'n_test_{split}']):
                    raise ValueError(f'Count mismatch: {tag}/{model}/{split}')
                row[f'n_test_{split}'] = len(df)
                for metric, value in metrics(df).items():
                    col = f'{split}_{metric}'
                    np.testing.assert_allclose(value, summary.loc[model,col], rtol=1e-7, atol=1e-8,
                                               err_msg=f'{tag}/{model}/{col}')
                    row[col] = value
            if tag != 'mechanistic':
                for col in ['cv_rmse_mean','cv_rmse_std','cv_r2_mean','cv_r2_std','n_iter']:
                    row[col] = summary.loc[model,col]
            rows.append(row)
    perf = pd.DataFrame(rows)
    print('Verified identical keys and targets:', {k:len(v) for k,v in reference.items()})
    reductions = []
    for split in SPLITS:
        col = f'{split}_rmse'
        swb = perf.loc[perf.framework.eq('M1'),col].iloc[0]
        for model in ['RF','GB','XGB']:
            pure = perf.loc[perf.framework.eq('M2') & perf.model.eq(model),col].iloc[0]
            hybrid = perf.loc[perf.framework.eq('M3') & perf.model.eq(model),col].iloc[0]
            for comparison, baseline, candidate in [('M1 to M2',swb,pure),('M1 to M3',swb,hybrid),('M2 to M3',pure,hybrid)]:
                reductions.append(dict(split=split, model=model, comparison=comparison,
                    baseline_rmse=baseline, candidate_rmse=candidate,
                    rmse_reduction_mm=baseline-candidate,
                    rmse_reduction_pct=100*(baseline-candidate)/baseline))
    reduction = pd.DataFrame(reductions)
    figures = OUT / 'figures'
    figures.mkdir(parents=True, exist_ok=True)
    perf.to_csv(OUT/'ablation_performance_summary.csv',index=False)
    reduction.to_csv(OUT/'ablation_rmse_reduction.csv',index=False)
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors = {'M1':'#B77932','M2':'#7793B5','M3':'#268477'}
    def save(fig, name):
        fig.tight_layout()
        for ext in ['png','pdf']:
            fig.savefig(figures/f'{name}.{ext}',dpi=300,bbox_inches='tight')
        plt.close(fig)
    for metric, ylabel in [('rmse','RMSE (mm)'),('r2','R²')]:
        fig, axes = plt.subplots(1,2,figsize=(11,4.5),sharey=True)
        for ax, split in zip(axes,SPLITS):
            vals = perf[f'{split}_{metric}']
            bars = ax.bar(np.arange(len(perf)), vals, color=[colors[f] for f in perf.framework])
            ax.set_xticks(range(len(perf)), [f'{f}\n{m}' for f,m in zip(perf.framework,perf.model)])
            ax.bar_label(bars,fmt='%.2f' if metric=='rmse' else '%.3f',padding=3,fontsize=9)
            ax.set_title(f'{split.capitalize()} test (n = {len(reference[split]):,})')
            ax.axhline(0,color='black',linewidth=.7)
            ax.margins(y=.18)
        axes[0].set_ylabel(ylabel)
        save(fig,f'ablation_{metric}_comparison')
    fig, ax = plt.subplots(figsize=(7,4.5))
    x = np.arange(3)
    for i, split in enumerate(SPLITS):
        vals = reduction.query('comparison == "M2 to M3" and split == @split').set_index('model').loc[['RF','GB','XGB'],'rmse_reduction_pct']
        bars = ax.bar(x+(i-.5)*.35,vals,width=.35,label=f'{split.capitalize()} test',color=['#7793B5','#268477'][i])
        ax.bar_label(bars,fmt='%.1f%%',padding=3)
    ax.set_xticks(x,['RF','GB','XGB'])
    ax.set_ylabel('RMSE reduction relative to pure ML (%)')
    ax.axhline(0,color='black',linewidth=.7)
    ax.margins(y=.22)
    ax.legend(frameon=False)
    save(fig,'mechanistic_contribution')
    print(perf[['framework','model','internal_rmse','external_rmse']].to_string(index=False))
    print('\nMean percentage RMSE reductions:')
    print(reduction.groupby(['comparison','split']).rmse_reduction_pct.mean().unstack().round(2))
    print('\nSaved:',OUT)

if __name__ == '__main__':
    main()
