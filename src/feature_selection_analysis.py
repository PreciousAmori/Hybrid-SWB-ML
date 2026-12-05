"""Training-only, grouped feature-reduction sensitivity analysis."""
import os
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from xgboost import XGBRegressor

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
READY = Path(os.getenv('READY_DIR', ROOT / 'data/processed/ml_ready_hybrid'))
OUT = ROOT / 'results/feature_selection'
SEED, JOBS, FOLDS, REPEATS = 42, 5, 5, 10
EPS, CORR = 1e-12, 0.95
PROTECTED = {'SWD_mech', 'SWD_prev_mm', 'RO_CN', 'DP', 'savi_is_sentinel'}
# Prefer physically interpretable predictors over redundant calendar encodings.
PREFERRED = ['DAP', 'Cum_GDD_base10_Cd', 'Cum_ETref_mm', 'Cum_Irrigation_mm',
             'DOY', 'GDD_base10_Cd', 'SAVI', 'ETref_mm', 'ETa_SIMS']


def prefilter(x):
    variance = x.var(ddof=0)
    corr = x.corr().abs()
    priority = sorted(x.columns, key=lambda c: (
        c not in PROTECTED, c not in PREFERRED, x[c].isna().mean(),
        PREFERRED.index(c) if c in PREFERRED else len(PREFERRED), c))
    keep, reasons = [], {}
    for c in priority:
        if c in PROTECTED:
            keep.append(c)
        elif pd.isna(variance[c]) or variance[c] <= EPS:
            reasons[c] = 'constant/near-constant or all missing'
        else:
            match = next((k for k in keep if corr.loc[c, k] >= CORR), None)
            if match is None:
                keep.append(c)
            else:
                reasons[c] = f'correlated with {match}'
    return [c for c in x if c in keep], reasons


def pipeline(model):
    return make_pipeline(SimpleImputer(strategy='median', keep_empty_features=True), clone(model))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    x = pd.read_parquet(READY / 'X_train_raw.parquet')
    y = pd.read_parquet(READY / 'y_train.parquet')['SWD_obs']
    groups = pd.read_parquet(READY / 'groups_train.parquet')['group']
    assert x.shape == (29962, 55) and len(y) == len(groups) == len(x)
    assert PROTECTED <= set(x) and y.notna().all() and groups.notna().all()
    summary = pd.read_csv(ROOT / 'results/full_hybrid.csv')
    assert set(summary.model) == {'RF', 'GB', 'XGB'}
    assert (summary.n_features == 55).all() and (summary.n_train == len(x)).all()
    assert (summary.n_iter == 10).all()
    models = {'RF': RandomForestRegressor(random_state=SEED, n_jobs=1),
              'GB': GradientBoostingRegressor(random_state=SEED),
              'XGB': XGBRegressor(random_state=SEED, n_jobs=1,
                                  objective='reg:squarederror', tree_method='hist')}
    for row in summary.itertuples():
        models[row.model].set_params(**json.loads(row.best_params))
    print('Training data:', x.shape, 'Groups:', groups.nunique(), flush=True)
    # Descriptive diagnostics only; never used to select outer-fold features.
    corr = x.corr()
    corr.to_csv(OUT / 'correlation_matrix.csv')
    pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(x) for b in x.columns[i+1:]
             if abs(corr.loc[a, b]) >= CORR]
    pd.DataFrame(pairs, columns=['feature_1', 'feature_2', 'r']).to_csv(
        OUT / 'high_correlation_pairs.csv', index=False)
    stats = x.describe().T
    stats['variance'] = x.var(ddof=0)
    stats['unique'] = x.nunique()
    stats['missing_fraction'] = x.isna().mean()
    stats['dominant_fraction'] = x.apply(lambda s: s.value_counts(normalize=True).max())
    stats.to_csv(OUT / 'predictor_variability.csv')
    scores, selections, importance = [], [], []
    for fold, (tr, va) in enumerate(GroupKFold(FOLDS).split(x, y, groups), 1):
        xt, xv, yt, yv = x.iloc[tr], x.iloc[va], y.iloc[tr], y.iloc[va]
        pre, reasons = prefilter(xt)
        inner_scores = []
        # Inner validation is used only to estimate importance, never outer validation.
        for inner, (it, iv) in enumerate(GroupKFold(FOLDS).split(xt, yt, groups.iloc[tr]), 1):
            # Fit inner screening independently; unavailable features receive zero importance.
            cols, _ = prefilter(xt.iloc[it][pre])
            rf = pipeline(models['RF']).fit(xt.iloc[it][cols], yt.iloc[it])
            imp = permutation_importance(rf, xt.iloc[iv][cols], yt.iloc[iv],
                scoring='neg_root_mean_squared_error', n_repeats=REPEATS,
                random_state=SEED, n_jobs=JOBS)
            inner_scores.append(pd.Series(imp.importances_mean, index=cols).reindex(pre, fill_value=0))
            print(f'Outer {fold}/{FOLDS}, importance {inner}/{FOLDS}', flush=True)
        imps = pd.DataFrame(inner_scores)
        mean = imps.mean()
        selected = [c for c in pre if mean[c] > 0 or c in PROTECTED]
        for c in pre:
            importance.append(dict(fold=fold, feature=c, mean_rmse_increase=mean[c],
                                   sd_across_inner_folds=imps[c].std()))
        for c in x:
            selections.append(dict(fold=fold, feature=c, prefilter=c in pre,
                selected=c in selected, reason=reasons.get(c, 'non-positive importance'
                    if c not in selected else 'retained')))
        for config, cols in [('Full', list(x)), ('Prefilter', pre), ('Selected', selected)]:
            for name, model in models.items():
                fitted = pipeline(model).fit(xt[cols], yt)
                pred = fitted.predict(xv[cols])
                scores.append(dict(fold=fold, configuration=config, model=name,
                    n_features=len(cols), rmse=np.sqrt(mean_squared_error(yv, pred)),
                    mae=mean_absolute_error(yv, pred), r2=r2_score(yv, pred)))
                print(scores[-1], flush=True)
        pd.DataFrame(scores).to_csv(OUT / 'feature_configuration_cv_folds.csv', index=False)
        pd.DataFrame(selections).to_csv(OUT / 'feature_screening_summary.csv', index=False)
        pd.DataFrame(importance).to_csv(OUT / 'permutation_importance.csv', index=False)
    results = pd.DataFrame(scores)
    agg = results.groupby(['model', 'configuration'])[['n_features', 'rmse', 'mae', 'r2']].agg(['mean', 'std'])
    agg.columns = ['_'.join(c) for c in agg.columns]
    agg.to_csv(OUT / 'feature_configuration_performance.csv')
    pd.DataFrame(selections).groupby('feature')[['prefilter', 'selected']].mean().to_csv(
        OUT / 'feature_selection_frequency.csv')
    fig, ax = plt.subplots(figsize=(14, 12))
    im = ax.imshow(corr, cmap='RdBu_r', vmin=-1, vmax=1)
    ax.set_xticks(range(len(x.columns)), x.columns, rotation=90, fontsize=6)
    ax.set_yticks(range(len(x.columns)), x.columns, fontsize=6)
    fig.colorbar(im, ax=ax, label='Pearson r', shrink=.75)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'correlation_heatmap.{ext}', dpi=300)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, config in enumerate(['Full', 'Prefilter', 'Selected']):
        a = agg.xs(config, level='configuration').reindex(['RF', 'GB', 'XGB'])
        ax.bar(np.arange(3)+(i-1)*.25, a.rmse_mean, .25, yerr=a.rmse_std,
               capsize=3, label=config)
    ax.set_xticks(range(3), ['RF', 'GB', 'XGB'])
    ax.set_ylabel('Grouped CV RMSE (mm)')
    ax.legend(frameon=False)
    fig.tight_layout()
    for ext in ['png', 'pdf']:
        fig.savefig(OUT / f'feature_configuration_comparison.{ext}', dpi=300)
    plt.close(fig)
    print(agg.round(3).to_string())


if __name__ == '__main__':
    main()
