"""Format existing SHAP results as Table S3; no model fitting or SHAP computation."""
import os
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn

parser = argparse.ArgumentParser()
parser.add_argument('--input', type=Path, help='Path to Table_S_SHAP_individual.csv')
args = parser.parse_args()
root = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1])).resolve()
if args.input:
    source = args.input
else:
    matches = sorted(root.rglob('Table_S_SHAP_individual.csv'))
    if len(matches) != 1:
        raise SystemExit(f'Expected one CSV, found {len(matches)}: {matches}. Use --input to specify the correct file.')
    source = matches[0]

df = pd.read_csv(source)
required = ['feature_raw', 'label', 'group', 'mean_abs_shap', 'importance_pct']
assert set(required).issubset(df.columns), 'Missing required columns'
assert len(df) == 55 and df.feature_raw.is_unique, 'Expected 55 unique predictors'
assert df[required].notna().all().all(), 'Missing values'
v = df[['mean_abs_shap', 'importance_pct']].to_numpy(dtype=float)
assert np.isfinite(v).all() and (v >= 0).all(), 'Invalid importance values'
assert np.isclose(v[:,1].sum(), 100, atol=.01), 'Importance percentages do not sum to 100'
assert np.allclose(v[:,1], 100*v[:,0]/v[:,0].sum(), atol=.002, rtol=0), 'Inconsistent normalized importance'
df = df.sort_values('importance_pct', ascending=False)

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Inches(8.5), Inches(11)
sec.left_margin = sec.right_margin = Inches(.75)
sec.top_margin = sec.bottom_margin = Inches(.75)
normal = doc.styles['Normal']
normal.font.name = 'Times New Roman'
normal.font.size = Pt(11)
normal.font.color.rgb = RGBColor(0,0,0)
normal.paragraph_format.space_after = Pt(0)
normal.paragraph_format.line_spacing = 1.0
p = doc.add_paragraph()
p.add_run('Table S3. ').bold = True
p.add_run('Individual predictor importance based on mean absolute SHAP values and normalized relative contributions for the CV-selected hybrid RF model.')
p.paragraph_format.space_after = Pt(6)
p.paragraph_format.keep_with_next = True

t = doc.add_table(rows=1, cols=4)
t.autofit = False
widths = [1.85, 1.95, 1.6, 1.6]
for col, w in zip(t.columns, widths): col.width = Inches(w)

def border(parent, tag, sides):
    b = OxmlElement(tag)
    for side, val in sides.items():
        e = OxmlElement('w:'+side)
        e.set(qn('w:val'), val)
        if val == 'single':
            e.set(qn('w:sz'), '6')
            e.set(qn('w:color'), '000000')
        b.append(e)
    parent.append(b)

border(t._tbl.tblPr, 'w:tblBorders', dict(top='single', bottom='single', left='nil', right='nil', insideH='nil', insideV='nil'))
headers = ['Predictor', 'Predictor group', 'Mean absolute SHAP (mm)', 'Relative importance (%)']
for c, h in zip(t.rows[0].cells, headers):
    c.text = h
    border(c._tc.get_or_add_tcPr(), 'w:tcBorders', {'bottom':'single'})
t.rows[0]._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
for r in df.itertuples(index=False):
    cells = t.add_row().cells
    for c, value in zip(cells, [r.label, r.group, f'{r.mean_abs_shap:.3f}', f'{r.importance_pct:.2f}']):
        c.text = str(value)
for i, row in enumerate(t.rows):
    row._tr.get_or_add_trPr().append(OxmlElement('w:cantSplit'))
    for j, c in enumerate(row.cells):
        c.width = Inches(widths[j])
        for p in c.paragraphs:
            p.alignment = WD_ALIGN_PARAGRAPH.RIGHT if j >= 2 else WD_ALIGN_PARAGRAPH.LEFT
            p.paragraph_format.space_after = Pt(2)
            p.paragraph_format.space_before = Pt(2)
            for run in p.runs:
                run.font.name = 'Times New Roman'
                run.font.size = Pt(11)
                run.font.color.rgb = RGBColor(0,0,0)
                run.bold = i == 0
p = doc.add_paragraph('Note: Relative importance is the mean absolute SHAP value of each predictor divided by the sum across all 55 predictors, expressed as a percentage. Values are rounded for presentation.')
p.paragraph_format.space_before = Pt(6)
out = source.parent / 'Table_S3_Formatted.docx'
doc.save(out)
print(f'Input: {source}\nPredictors: {len(df)}\nTotal relative importance: {df.importance_pct.sum():.6f}%\nSaved: {out}')
