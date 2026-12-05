"""Reproduce conformal bounds from saved RF predictions; verify published metrics before export. No fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from docx import Document
from docx.shared import Inches, Pt
ROOT=Path(os.getenv('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
OUT=ROOT/'results/manuscript/uncertainty'
SRC=ROOT/'results/preds_model_eval'
SPLITS=['calibration','internal','external']; METHODS=['U1','U2','U3']
KEYS=['site_id','year','plot_id','date']; BINS=['Low','Moderate','High']
COLORS=['#A6A6A6','#7296B8','#27866C']; HATCH=['','///','xxx']
plt.rcParams.update({'font.size':10,'axes.labelsize':11,'axes.titlesize':11,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def read(s):
    d=pd.read_csv(SRC/f'preds_{s}_full_hybrid_RF.csv',dtype={'plot_id':str,'site_id':str})
    d.date=pd.to_datetime(d.date,errors='raise').dt.normalize(); d.year=d.year.astype(int); d.plot_id=d.plot_id.str.strip(); d.site_id=d.site_id.str.lower().str.strip()
    if d[KEYS].isna().any().any() or d.duplicated(KEYS).any() or not np.isfinite(d[['y_true','y_pred']]).all().all(): raise ValueError(f'Invalid {s} predictions')
    return d.sort_values(KEYS).reset_index(drop=True)
def bins(x): return pd.cut(x,[-np.inf,50,100,np.inf],labels=BINS)
def q(x,alpha):
    x=np.sort(np.asarray(x)); k=int(np.ceil((len(x)+1)*(1-alpha)))
    if not 1<=k<=len(x): raise ValueError('Insufficient calibration observations')
    return float(x[k-1])
def metric(d,m):
    lo=d[m+'_lo']; hi=d[m+'_hi']; y=d.y_true
    return {'n':len(d),'PICP (%)':100*((y>=lo)&(y<=hi)).mean(),'MPIW (mm)':(hi-lo).mean(),'Lower misses (%)':100*(y<lo).mean(),'Upper misses (%)':100*(y>hi).mean()}
def save(fig,name):
    for ext in ['png','pdf']: fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def table(d,name,caption,note):
    d.to_csv(OUT/f'{name}.csv',index=False,encoding='utf-8-sig'); doc=Document(); sec=doc.sections[0]; sec.page_width=Inches(8.5); sec.page_height=Inches(11); sec.left_margin=sec.right_margin=Inches(.7)
    doc.styles['Normal'].font.name='Times New Roman'; doc.styles['Normal'].font.size=Pt(11)
    doc.add_paragraph(caption).runs[0].bold=True; t=doc.add_table(rows=1,cols=len(d.columns)); t.style='Table Grid'
    for c,h in zip(t.rows[0].cells,d.columns): c.text=str(h); c.paragraphs[0].runs[0].bold=True
    for row in d.itertuples(index=False,name=None):
        for c,v in zip(t.add_row().cells,row): c.text=f'{v:.2f}' if isinstance(v,(float,np.floating)) else str(v)
    doc.add_paragraph(note); doc.save(OUT/f'{name}.docx')
def main():
    ds={s:read(s) for s in SPLITS}; assert [len(ds[s]) for s in SPLITS]==[4294,8614,2900]
    groups=[set(map(tuple,d[KEYS[:3]].to_numpy())) for d in ds.values()]; assert all(not groups[i]&groups[j] for i in range(3) for j in range(i))
    assert set(ds['external'].site_id)=={'scal'}
    c=ds['calibration']; e=c.y_true-c.y_pred; globalq=q(abs(e),.05); rows=[]; quant={}
    for b in BINS:
        r=e[bins(c.y_pred)==b]; quant[b]=(q(abs(r),.05),q(-r,.025),q(r,.025)); rows.append([b,len(r),globalq,*quant[b]])
    qt=pd.DataFrame(rows,columns=['Predicted SWD bin','n','U1 q','U2 q','U3 lower q','U3 upper q'])
    overall=[]
    for s,d in ds.items():
        d['pred_bin']=bins(d.y_pred); d['ref_bin']=bins(d.y_true)
        for m in METHODS:
            if m=='U1': l=u=globalq
            else:
                l=d.pred_bin.map({b:quant[b][0 if m=='U2' else 1] for b in BINS}).astype(float); u=d.pred_bin.map({b:quant[b][0 if m=='U2' else 2] for b in BINS}).astype(float)
            d[m+'_lo']=d.y_pred-l; d[m+'_hi']=d.y_pred+u
            assert (d[m+'_hi']>=d[m+'_lo']).all()
            overall.append({'Dataset':s,'Approach':m,**metric(d,m)})
    a=pd.DataFrame(overall); ext=ds['external']; diag=[]
    for b in BINS+['Overall']:
        z=ext if b=='Overall' else ext[ext.ref_bin==b]
        diag.append({'Reference SWD range':b,'n':len(z),**{m+' PICP (%)':metric(z,m)['PICP (%)'] for m in METHODS}})
    b=pd.DataFrame(diag)
    # Dynamically validate reconstructed uncertainty results
    saved_dir = ROOT / 'results/uncertainty/adaptive'

    method_map = {
        'U1': 'U1_Global',
        'U2': 'U2_Conditional',
        'U3': 'U3_Asymmetric'
    }

    def check(actual, expected, message):
        np.testing.assert_allclose(
            actual, expected,
            rtol=0, atol=1e-6,
            equal_nan=False,
            err_msg=message
        )

    # 1. Verify overall uncertainty metrics
    saved = pd.read_csv(
        saved_dir / 'uncertainty_comparison.csv'
    ).set_index(['dataset', 'method'])

    assert saved.index.is_unique
    assert set(saved.index) == {
        (s, method_map[m])
        for s in SPLITS for m in METHODS
    }

    metric_map = {
        'n': ('n', 1),
        'PICP (%)': ('PICP', 100),
        'MPIW (mm)': ('MPIW_mm', 1),
        'Lower misses (%)': ('below_pct', 1),
        'Upper misses (%)': ('above_pct', 1)
    }

    for _, row in a.iterrows():
        ref = saved.loc[
            (row['Dataset'], method_map[row['Approach']])
        ]

        for current, (original, scale) in metric_map.items():
            check(
                row[current], ref[original] * scale,
                f"Overall metrics: {row['Dataset']}, "
                f"{row['Approach']}, {current}"
            )

    # 2. Verify reference SWD category metrics
    saved_bins = pd.read_csv(
        saved_dir / 'coverage_by_SWD.csv'
    ).set_index(['dataset', 'method', 'SWD_category'])

    assert saved_bins.index.is_unique
    assert set(saved_bins.index) == {
        (s, method_map[m], category)
        for s in SPLITS
        for m in METHODS
        for category in BINS
    }

    for s, d in ds.items():
        for category in BINS:
            z = d[d.ref_bin == category]

            for m in METHODS:
                ref = saved_bins.loc[
                    (s, method_map[m], category)
                ]
                met = metric(z, m)

                for current, (original, scale) in metric_map.items():
                    check(
                        met[current], ref[original] * scale,
                        f"SWD category: {s}, {m}, "
                        f"{category}, {current}"
                    )

    # 3. Verify calibration quantiles
    saved_q = pd.read_csv(
        saved_dir / 'calibration_thresholds.csv'
    ).set_index('category')

    assert saved_q.index.is_unique
    assert set(saved_q.index) == set(BINS)

    for _, row in qt.iterrows():
        ref = saved_q.loc[row['Predicted SWD bin']]

        check(
            row['n'], ref['n_calibration'],
            'Calibration category sample count'
        )
        check(
            row['U2 q'], ref['q_symmetric'],
            'U2 calibration quantile'
        )
        check(
            row['U3 lower q'], ref['q_lower'],
            'U3 lower calibration quantile'
        )
        check(
            row['U3 upper q'], ref['q_upper'],
            'U3 upper calibration quantile'
        )

    # 4. Verify individual prediction interval bounds
    for s, d in ds.items():
        for m in METHODS:
            ref = pd.read_csv(
                saved_dir /
                f'intervals_{s}_{method_map[m]}.csv',
                dtype={'site_id': str, 'plot_id': str}
            )

            ref['date'] = pd.to_datetime(
                ref['date'], errors='raise'
            ).dt.normalize()

            ref['year'] = ref['year'].astype(int)
            ref['site_id'] = ref['site_id'].str.lower().str.strip()
            ref['plot_id'] = ref['plot_id'].str.strip()

            assert not ref.duplicated(KEYS).any()

            ref = ref.sort_values(KEYS).reset_index(drop=True)

            assert len(ref) == len(d)

            pd.testing.assert_frame_equal(
                d[KEYS], ref[KEYS],
                check_dtype=False
            )

            for col in ['y_true', 'y_pred']:
                check(d[col], ref[col], f'{s}/{m}/{col}')

            check(d[m+'_lo'], ref['lower'], f'{s}/{m}/lower')
            check(d[m+'_hi'], ref['upper'], f'{s}/{m}/upper')

            covered = (
                (d.y_true >= d[m+'_lo']) &
                (d.y_true <= d[m+'_hi'])
            )

            assert np.array_equal(
                covered.to_numpy(),
                ref['covered'].to_numpy()
            ), f'Coverage mismatch: {s}/{m}'

    print('SUCCESS: Overall uncertainty metrics verified.')
    print('SUCCESS: SWD category metrics verified.')
    print('SUCCESS: Calibration quantiles verified.')
    print('SUCCESS: All nine interval datasets verified.')

    print(a.to_string(index=False))
    print(qt.to_string(index=False))
    print(b.to_string(index=False))

    selected=[(2022,str(p)) for p in [11,12,14,46,13,15,49]]+[(2023,'44')]; plots={k:g.sort_values('date') for k,g in ext.groupby(['year','plot_id'])}; assert len(plots)==20 and all(k in plots for k in selected)
    OUT.mkdir(parents=True,exist_ok=True)
    note='PICP = prediction interval coverage probability; MPIW = mean prediction interval width. Nominal coverage: 95%. U1: global symmetric; U2: SWD-dependent symmetric; U3: SWD-dependent asymmetric.'
    table(a[['Dataset','Approach','PICP (%)','MPIW (mm)']],'Table_6','Table 6. Predictive uncertainty performance across datasets.',note)
    b['Reference SWD range']=['≤50 mm','>50–100 mm','>100 mm','Overall']; table(b,'Table_7','Table 7. External coverage by reference SWD range.',note+' Ranges are diagnostic, not irrigation thresholds.')
    table(qt,'Table_S_calibration_quantiles','Supplementary table. Calibration residual quantiles (mm).','Bins use predicted SWD: ≤50, >50–100, >100 mm. U3 uses separate tail quantiles.')
    a.to_csv(OUT/'uncertainty_full_metrics.csv',index=False); ext.to_csv(OUT/'external_intervals_verified.csv',index=False)
    ymin=25*np.floor(min(0,ext.U3_lo.min(),ext.y_true.min())/25); ymax=25*np.ceil(max(ext.U3_hi.max(),ext.y_true.max())/25)
    def panels(keys, name):
        nrows = int(np.ceil(len(keys)/2))
        fig, axs = plt.subplots(nrows, 2, figsize=(8.5, 10),
        #fig, axs = plt.subplots(nrows, 2, figsize=(7.5, 10),
                                sharey=True, squeeze=False)
        for i, (ax, k) in enumerate(zip(axs.flat, keys)):
            z = plots[k]
            met = metric(z, 'U3')
            x = z.date.to_numpy()
            ax.fill_between(x, z.U3_lo.to_numpy(), z.U3_hi.to_numpy(),
                            color='#7296B8', alpha=.24, label='Nominal 95% interval')
            ax.plot(x, z.y_pred, color='#4477AA', lw=1.5, label='Predicted SWD')
            ax.plot(x, z.y_true, color='#C87532', ls='--', lw=1.5, label='Reference SWD')
            ax.set_ylim(ymin, ymax)
            ax.set_title(f'({chr(97+i)}) Plot {k[1]}, {k[0]}', loc='left')
            ax.text(.02, .97,
                    f"PICP: {met['PICP (%)']:.1f}%\n"
                    f"MPIW: {met['MPIW (mm)']:.1f} mm",
                    transform=ax.transAxes, ha='left', va='top',
                    fontsize=9, linespacing=1.2)
            ax.xaxis.set_major_locator(mdates.MonthLocator())
            ax.xaxis.set_major_formatter(mdates.DateFormatter('%b'))
            ax.grid(axis='y', alpha=.15)
            ax.tick_params(axis='y', labelleft=(i % 2 == 0))
        for ax in list(axs.flat)[len(keys):]:
            ax.set_visible(False)
        h, l = axs.flat[0].get_legend_handles_labels()
        fig.legend([h[1], h[2], h[0]], [l[1], l[2], l[0]],
                   loc='upper center', ncol=3, frameon=False, fontsize=10)
        fig.supylabel('SWD (mm)', x=.015)
        fig.supxlabel('Date', y=.015)
        fig.subplots_adjust(left=.12, right=.98, top=.92, bottom=.065,
                            hspace=.48, wspace=.12)
        save(fig, name)
    panels(selected,'Figure_8'); remaining=sorted(set(plots)-set(selected)); panels(remaining[:6],'Figure_S_uncertainty_1'); panels(remaining[6:],'Figure_S_uncertainty_2')
    pd.DataFrame([{'year':k[0],'plot_id':k[1],**metric(z,'U3')} for k,z in plots.items()]).to_csv(OUT/'plot_year_metrics.csv',index=False)
    fig,axs=plt.subplots(1,2,figsize=(7.5,3.8)); x=np.arange(3)
    for i,m in enumerate(METHODS):
        z=a[a.Approach==m]; axs[0].bar(x+(i-1)*.25,z['PICP (%)'],.24,color=COLORS[i],hatch=HATCH[i],edgecolor='black',linewidth=.6,label=m); axs[1].bar(x+(i-1)*.25,z['MPIW (mm)'],.24,color=COLORS[i],hatch=HATCH[i],edgecolor='black',linewidth=.6)
    axs[0].axhline(95,color='black',ls='--',lw=1); axs[0].set_ylim(0,105); axs[0].set_ylabel('PICP (%)'); axs[1].set_ylabel('MPIW (mm)'); axs[1].set_ylim(0,100)
    for ax in axs: ax.set_xticks(x,['Calibration','Internal','External'],rotation=20)
    fig.legend(*axs[0].get_legend_handles_labels(),loc='upper center',ncol=3,frameon=False); fig.subplots_adjust(top=.82,bottom=.22,wspace=.38); save(fig,'Figure_S_uncertainty_comparison'); print('Saved:',OUT)
if __name__=='__main__': main()
