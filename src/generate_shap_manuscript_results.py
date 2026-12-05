"""Publication SHAP outputs; no model fitting. Run in the existing Colab environment."""
import os, json
from pathlib import Path
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import shap
from sklearn.ensemble import RandomForestRegressor
from matplotlib.text import Text
from docx import Document
from docx.shared import Pt

ROOT=Path(os.getenv('PROJECT_ROOT',Path(__file__).resolve().parents[1]))
READY=Path(os.getenv('READY_DIR', str(ROOT / 'data/processed/ml_ready_hybrid')))
RESULTS=ROOT/'results'
SOURCE=RESULTS/'shap/full_hybrid/shap_global_importance.csv'
OUT=RESULTS/'manuscript/shap'
GROUPS = {
 'Crop & temporal': 'DAP DOY Day Month Week Year cos_DOY sin_DOY unix_ts Cum_GDD_base10_Cd GDD_base10_Cd GDD_base4p4_Cd',
 'Meteorological': 'ETref_mm Precip_mm RelHum_pct SoilTemp_C_10cm SolarRad_MJ_m2_d T_high_C T_low_C WindSpeed_m_s Cum_ETref_mm',
 'Soil': 'AWC FC WP Ksat_um_s pct_clay pct_om pct_sand pct_silt',
 'Spatial': 'Easting Northing', 'Topographic': 'Elev_m Slope_deg TWI',
 'Management': 'Days_Since_Fert Irrigation_mm N_kg_ha Cum_Irrigation_mm',
 'Remote sensing': 'DSAVI SAVI savi_is_sentinel SAR_days_since SAR_obs VH_median_dB VH_median_last_dB VVVH_last_dB VV_median_dB VV_median_last_dB dVH_median_obs_dB dVV_median_obs_dB ETa_SIMS',
 'Mechanistic hydrology': 'DP RO_CN SWD_mech SWD_prev_mm'}
MAP={f:g for g,fs in GROUPS.items() for f in fs.split()}
LABEL=dict(zip('SWD_mech SWD_prev_mm Cum_GDD_base10_Cd Cum_ETref_mm unix_ts Days_Since_Fert GDD_base10_Cd GDD_base4p4_Cd ETa_SIMS Cum_Irrigation_mm Irrigation_mm N_kg_ha Precip_mm ETref_mm RelHum_pct SoilTemp_C_10cm SolarRad_MJ_m2_d T_high_C T_low_C WindSpeed_m_s pct_clay pct_sand pct_silt pct_om Ksat_um_s Elev_m Slope_deg RO_CN savi_is_sentinel SAR_days_since SAR_obs VV_median_dB VH_median_dB VV_median_last_dB VH_median_last_dB VVVH_last_dB dVV_median_obs_dB dVH_median_obs_dB cos_DOY sin_DOY'.split(), ['SWD mech.','SWD prev.','Cum. GDD (10)','Cum. ETref','Unix time','Days since fert.','GDD (10)','GDD (4.4)','ETa (SIMS)','Cum. irrigation','Irrigation','N rate','Precip.','ETref','RH','Soil temp.','Solar rad.','Tmax','Tmin','Wind speed','Clay','Sand','Silt','OM','Ksat','Elevation','Slope','RO','SAVI sensor','SAR recency','SAR obs.','VV','VH','VV last','VH last','VV−VH last','ΔVV','ΔVH','cos(DOY)','sin(DOY)']))
plt.rcParams.update({'font.size':11,'axes.labelsize':12,'axes.titlesize':12,'xtick.labelsize':10,'ytick.labelsize':10,'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
def label(f): return LABEL.get(f,f)
def save(fig,name):
    for ext in ('png','pdf'): fig.savefig(OUT/f'{name}.{ext}',dpi=600,bbox_inches='tight',facecolor='white')
    plt.close(fig)
def table(df,name,caption):
    df.to_csv(OUT/f'{name}.csv',index=False)
    doc=Document(); doc.add_paragraph(caption)
    t=doc.add_table(rows=1,cols=len(df.columns)); t.style='Light Shading Accent 1'
    for c,v in zip(t.rows[0].cells,df.columns): c.text=str(v)
    for row in df.itertuples(index=False,name=None):
        for c,v in zip(t.add_row().cells,row): c.text=f'{v:.4f}' if isinstance(v,float) else str(v)
    doc.styles['Normal'].font.size=Pt(10)
    doc.add_paragraph('Importance is normalized over all 55 predictors; grouped importance is the sum of individual mean absolute SHAP values.')
    doc.save(OUT/f'{name}.docx')
def main():
    meta=json.loads((RESULTS/'full_hybrid_best_model_meta.json').read_text())
    assert meta['best_model']=='RF', 'Expected CV-selected RF'
    model_path=Path(meta['best_model_path'])
    if not model_path.exists(): model_path=ROOT/'models'/model_path.name
    pipe=joblib.load(model_path)
    est=pipe.named_steps['model']; assert isinstance(est,RandomForestRegressor)
    X=pd.read_parquet(READY/'X_train_raw.parquet')
    assert X.shape==(29962,55) and set(X)==set(MAP), 'Unexpected training data or predictor set'
    assert list(X)==list(pipe.feature_names_in_), 'Feature order mismatch'
    sample=X.sample(n=3000,random_state=42)
    Z=pd.DataFrame(pipe.named_steps['imputer'].transform(sample),columns=X.columns,index=sample.index)
    assert np.isfinite(Z.to_numpy()).all()
    explainer=shap.TreeExplainer(est)
    V=np.asarray(explainer.shap_values(Z)); assert V.shape==Z.shape
    assert np.allclose(V.sum(axis=1)+float(np.asarray(explainer.expected_value).item()),est.predict(Z.to_numpy()),atol=1e-4,rtol=1e-6), 'SHAP additivity mismatch'
    imp=pd.DataFrame({'feature_raw':Z.columns,'mean_abs_shap':np.abs(V).mean(axis=0)})
    old=pd.read_csv(SOURCE)
    assert len(old)==55 and old.feature_raw.is_unique and set(old.feature_raw)==set(Z), 'Unexpected saved importance table'
    compare=imp.merge(old[['feature_raw','mean_abs_shap']],on='feature_raw',suffixes=('_new','_saved'),validate='one_to_one')
    delta=np.abs(compare.mean_abs_shap_new-compare.mean_abs_shap_saved)
    print('Maximum absolute importance discrepancy:',delta.max())
    assert np.allclose(compare.mean_abs_shap_new,compare.mean_abs_shap_saved,rtol=1e-4,atol=1e-6), 'Saved SHAP importance differs; check sample, seed, model and SHAP version before proceeding.'
    imp['importance_pct']=100*imp.mean_abs_shap/imp.mean_abs_shap.sum()
    imp['group']=imp.feature_raw.map(MAP); imp['label']=imp.feature_raw.map(label)
    imp=imp.sort_values('importance_pct',ascending=False).reset_index(drop=True)
    group=imp.groupby('group').agg(n_features=('feature_raw','size'),mean_abs_shap=('mean_abs_shap','sum'),importance_pct=('importance_pct','sum')).sort_values('importance_pct',ascending=False).reset_index()
    OUT.mkdir(parents=True,exist_ok=True)
    compare.to_csv(OUT/'shap_verification.csv',index=False)
    table(imp,'Table_S_SHAP_individual','Individual SHAP importance for the hybrid RF model.')
    table(group,'Table_S_SHAP_grouped','Grouped SHAP importance for the hybrid RF model.')
    top=imp.head(15); order=[Z.columns.get_loc(f) for f in top.feature_raw]
    fig,axs=plt.subplots(2,2,figsize=(12,11),gridspec_kw={'height_ratios':[1.4,1]},layout='constrained')
    def bars(ax,df,names,title):
        colors=['#27866C' if g=='Mechanistic hydrology' else '#7296B8' for g in df.group]
        b=ax.barh(np.arange(len(df)),df.importance_pct,color=colors,edgecolor='black',linewidth=.4)
        ax.set_yticks(np.arange(len(df)),names); ax.invert_yaxis(); ax.bar_label(b,fmt='%.1f%%',padding=3,fontsize=10)
        ax.set_xlim(0,df.importance_pct.max()*1.23); ax.set_xlabel('Relative SHAP importance (%)'); ax.set_title(title,loc='left')
    bars(axs[0,0],top,top.label,'(a) Individual importance')
    # Native SHAP beeswarm, restricted to the same 15 predictors (no remaining-feature aggregation).
    exp=shap.Explanation(values=V[:,order],data=Z.iloc[:,order].to_numpy(),feature_names=top.label.tolist())
    shap.plots.beeswarm(exp,max_display=15,order=np.arange(15),ax=axs[0,1],plot_size=None,show=False,color_bar=True,group_remaining_features=False)
    axs[0,1].set_title('(b) SHAP summary',loc='left'); axs[0,1].set_xlabel('SHAP value (mm)')
    bars(axs[1,0],group,group.group,'(c) Grouped importance')
    def dep(ax,f,c,title):
        j=Z.columns.get_loc(f)
        p=ax.scatter(Z[f],V[:,j],c=Z[c],cmap='viridis',s=8,alpha=.75,linewidths=0,rasterized=True)
        ax.axhline(0,color='0.4',lw=.7,ls='--'); ax.set_xlabel(label(f)); ax.set_ylabel('SHAP value (mm)'); ax.set_title(title,loc='left')
        ax.figure.colorbar(p,ax=ax,label=label(c),pad=.02)
    dep(axs[1,1],'SWD_mech','SAVI','(d) Mechanistic SWD dependence'); axs[1,1].set_xlabel('Mechanistic SWD (mm)')
    # SHAP sets its own tick font sizes; use the actual beeswarm labels as reference.
    font_size = max(t.get_fontsize() for t in axs[0,1].get_yticklabels())
    print(f'Unified figure font size: {font_size:g} pt')
    def unify_fonts(figure):
        for axis in figure.axes:
            axis.tick_params(axis='both', which='both', labelsize=font_size)
            axis.title.set_fontsize(font_size)
            axis.xaxis.label.set_fontsize(font_size)
            axis.yaxis.label.set_fontsize(font_size)
        for text in figure.findobj(match=Text):
            text.set_fontsize(font_size)
    unify_fonts(fig)
    for ax in axs.flat:
        ax.set_title(ax.get_title(loc='left'), loc='left', fontsize=font_size, pad=12)
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.16, w_pad=0.08)
    save(fig,'Figure_9')
    pairs=[('Cum_ETref_mm','SWD_mech'),('ETa_SIMS','SAVI'),('SAVI','SWD_mech'),('SWD_prev_mm','Easting'),('VV_median_dB','SAVI'),('VH_median_dB','SAVI')]
    fig,axs=plt.subplots(3,2,figsize=(11,11),layout='constrained')
    for i,(ax,(f,c)) in enumerate(zip(axs.flat,pairs)): dep(ax,f,c,f'({chr(97+i)}) {label(f)}')
    unify_fonts(fig)
    for ax in axs.flat:
        ax.set_title(ax.get_title(loc='left'), loc='left', fontsize=font_size, pad=12)
    fig.get_layout_engine().set(h_pad=0.12, hspace=0.12, w_pad=0.08)
    save(fig,'Figure_S2')
    print(group.to_string(index=False)); print('Saved:',OUT)
if __name__=='__main__': main()
