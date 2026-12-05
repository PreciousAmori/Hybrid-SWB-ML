"""Correct DAP using manuscript Table 1; preserve the original master."""
import os
from pathlib import Path
import pandas as pd

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[2])).resolve()
SOURCE = ROOT / 'data/historical/TRAINING_MERGED_grouped_intersection_revised.parquet'
DEST = SOURCE.with_name(SOURCE.stem + '_dap_corrected.parquet')
DATES = {
    ('brule', 2016): '2016-05-12', ('brule', 2017): '2017-05-08',
    ('irt', 2020): '2020-04-24', ('irt', 2021): '2021-04-28',
    ('northplatte', 2021): '2021-06-03', ('northplatte', 2022): '2022-05-13',
    ('scal', 2022): '2022-05-11', ('scal', 2023): '2023-05-07',
    ('vri', 2023): '2023-04-24', ('vri', 2024): '2024-04-26',
}
original = pd.read_parquet(SOURCE)
keys = ['Field', 'Year_from_name', 'Plot_ID', 'Date']
assert len(original) == 45770 and not original[keys].isna().any().any()
assert not original.duplicated(keys).any()
site_year = list(zip(original.Field.astype(str).str.strip().str.lower(),
                     pd.to_numeric(original.Year_from_name, errors='raise').astype(int)))
assert set(site_year) == set(DATES), 'Unexpected site-year coverage'
planting = pd.Series(pd.to_datetime([DATES[k] for k in site_year]), index=original.index)
date = pd.to_datetime(original.Date, errors='raise').dt.normalize()
assert date.notna().all()
elapsed = (date - planting).dt.days
corrected = original.copy()
corrected['DAP'] = elapsed.clip(lower=0).astype('int64')
pd.testing.assert_frame_equal(original.drop(columns='DAP'), corrected.drop(columns='DAP'), check_exact=True)
audit = original[keys].copy()
audit['planting_date'] = planting
audit['old_DAP'] = original.DAP
audit['new_DAP'] = corrected.DAP
audit['changed'] = audit.old_DAP.ne(audit.new_DAP)
audit['preplanting'] = elapsed.lt(0)
summary = audit.groupby(['Field','Year_from_name']).agg(
    planting_date=('planting_date','first'), n=('new_DAP','size'),
    old_min=('old_DAP','min'), old_max=('old_DAP','max'),
    new_min=('new_DAP','min'), new_max=('new_DAP','max'),
    changed=('changed','sum'), preplanting=('preplanting','sum'))
if DEST.exists():
    pd.testing.assert_frame_equal(pd.read_parquet(DEST), corrected, check_exact=True)
else:
    corrected.to_parquet(DEST, index=False)
pd.testing.assert_frame_equal(pd.read_parquet(DEST).reset_index(drop=True), corrected.reset_index(drop=True), check_exact=True)
corrected.to_csv(DEST.with_suffix('.csv'), index=False)
summary.to_csv(DEST.with_name('dap_correction_audit.csv'))
print(summary.to_string())
print(f'\nChanged DAP records: {audit.changed.sum():,} / {len(original):,}')
print('Verified: all non-DAP columns unchanged.')
print(f'Original retained: {SOURCE}\nCorrected dataset: {DEST}')
