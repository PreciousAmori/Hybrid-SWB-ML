"""Evaluate standalone SWB (M1) on the existing ML evaluation partitions."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
READY = Path(os.getenv('MECH_READY_DIR', ROOT / 'data/processed/ml_ready_hybrid'))
MASTER = ROOT / 'data/TRAINING_MASTER_FINAL.parquet'
RESULTS = ROOT / 'results'
PREDS = RESULTS / 'preds_model_eval'
KEYS = ['site_id', 'year', 'plot_id', 'date']


def normalize(df):
    df = df.copy()
    df['site_id'] = df['site_id'].astype('string').str.strip().str.lower()
    df['plot_id'] = df['plot_id'].astype('string').str.strip()
    df['year'] = pd.to_numeric(df['year'], errors='raise').astype('Int64')
    df['date'] = pd.to_datetime(df['date'], errors='raise').dt.floor('D')
    if df[KEYS].isna().any().any() or df.duplicated(KEYS).any():
        raise ValueError('Missing or duplicate observation keys.')
    return df


def main():
    print("Master dataset:", MASTER)
    master = pd.read_parquet(MASTER).rename(columns={
        'Field': 'site_id', 'Year_from_name': 'year',
        'Plot_ID': 'plot_id', 'Date': 'date',
        'SWD_mm': 'reference', 'SWD_mech_mm': 'prediction'})
    master = normalize(master[KEYS + ['reference', 'prediction']])
    row = {'run_tag': 'mechanistic', 'feature_mode': 'full',
           'feature_set': 'mechanistic', 'model': 'SWB'}
    outputs = {}
    for split, label in [('calibration', 'calibration'),
                         ('test_internal', 'internal'), ('test_external', 'external')]:
        keys = pd.read_parquet(READY / f'keys_{split}.parquet')
        target = pd.read_parquet(READY / f'y_{split}.parquet')['SWD_obs'].to_numpy(dtype=float)
        matched = normalize(keys).merge(master, on=KEYS, how='left',
                                        validate='one_to_one', sort=False, indicator=True)
        if len(matched) != len(target) or not matched['_merge'].eq('both').all():
            raise ValueError(f'{split}: unmatched keys or row count mismatch.')
        ref = matched['reference'].to_numpy(dtype=float)
        pred = matched['prediction'].to_numpy(dtype=float)
        if not (np.isfinite(ref).all() and np.isfinite(pred).all() and np.isfinite(target).all()):
            raise ValueError(f'{split}: non-finite values.')
        np.testing.assert_allclose(ref, target, rtol=0, atol=1e-8, err_msg=f'{split}: target mismatch')
        outputs[label] = keys.reset_index(drop=True).assign(y_true=target, y_pred=pred)
        row[f'n_{split}'] = len(target)
        print(f'{label}: {len(target)} matched records; negative references: {(target < 0).sum()}')
        if label != 'calibration':
            row.update({f'{label}_r2': r2_score(target, pred),
                        f'{label}_rmse': np.sqrt(mean_squared_error(target, pred)),
                        f'{label}_mae': mean_absolute_error(target, pred),
                        f'{label}_bias_y_minus_yhat': np.mean(target - pred)})
    PREDS.mkdir(parents=True, exist_ok=True)
    for label, df in outputs.items():
        df.to_csv(PREDS / f'preds_{label}_full_mechanistic_SWB.csv', index=False)
    result = pd.DataFrame([row])
    result.to_csv(RESULTS / 'full_mechanistic.csv', index=False)
    print('\n', result.to_string(index=False))
    print('\nSaved:', RESULTS / 'full_mechanistic.csv')


if __name__ == '__main__':
    main()
