"""Redraw saved training-only Pearson matrix; no model fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.transforms import blended_transform_factory

ROOT = Path(os.getenv('PROJECT_ROOT', Path(__file__).resolve().parents[1]))
OUT = ROOT / 'results/feature_selection'
# Eight groups matching revised Table S1.
GROUPS = {
    'Crop & temporal': 'DAP DOY Day Month Week Year cos_DOY sin_DOY unix_ts Cum_GDD_base10_Cd GDD_base10_Cd GDD_base4p4_Cd'.split(),
    'Meteorological': 'Precip_mm ETref_mm Cum_ETref_mm RelHum_pct WindSpeed_m_s SolarRad_MJ_m2_d SoilTemp_C_10cm T_high_C T_low_C'.split(),
    'Soil': 'pct_clay pct_sand pct_silt pct_om Ksat_um_s AWC FC WP'.split(),
    'Spatial': 'Easting Northing'.split(),
    'Topographic': 'Elev_m Slope_deg TWI'.split(),
    'Management': 'Irrigation_mm Cum_Irrigation_mm N_kg_ha Days_Since_Fert'.split(),
    'Remote sensing': 'SAVI DSAVI savi_is_sentinel ETa_SIMS VV_median_dB VH_median_dB VV_median_last_dB VH_median_last_dB VVVH_last_dB dVV_median_obs_dB dVH_median_obs_dB SAR_obs SAR_days_since'.split(),
    'Mechanistic hydrology': 'SWD_mech SWD_prev_mm RO_CN DP'.split(),
}
LABELS = dict(zip('cos_DOY sin_DOY unix_ts Cum_GDD_base10_Cd GDD_base10_Cd GDD_base4p4_Cd Precip_mm ETref_mm Cum_ETref_mm RelHum_pct WindSpeed_m_s SolarRad_MJ_m2_d SoilTemp_C_10cm T_high_C T_low_C pct_clay pct_sand pct_silt pct_om Ksat_um_s Elev_m Slope_deg Irrigation_mm Cum_Irrigation_mm N_kg_ha Days_Since_Fert savi_is_sentinel ETa_SIMS VV_median_dB VH_median_dB VV_median_last_dB VH_median_last_dB VVVH_last_dB dVV_median_obs_dB dVH_median_obs_dB SAR_obs SAR_days_since SWD_mech SWD_prev_mm RO_CN'.split(), ['cos(DOY)','sin(DOY)','Unix time','Cum. GDD (10)','GDD (10)','GDD (4.4)','Precip.','ETref','Cum. ETref','RH','Wind speed','Solar rad.','Soil temp.','Tmax','Tmin','Clay','Sand','Silt','OM','Ksat','Elevation','Slope','Irrigation','Cum. irrigation','N rate','Days since fert.','SAVI sensor','ETa (SIMS)','VV','VH','VV last','VH last','VV−VH last','ΔVV','ΔVH','SAR obs.','SAR recency','SWD mech.','SWD prev.','RO']))

def main():
    corr = pd.read_csv(OUT / 'correlation_matrix.csv', index_col=0)
    order = [c for cols in GROUPS.values() for c in cols]
    assert len(order) == len(set(order)) == 55
    assert corr.shape == (55,55) and set(corr.index) == set(corr.columns) == set(order), 'Matrix predictors do not match Table S1'
    corr = corr.loc[order, order]
    assert np.allclose(corr, corr.T, equal_nan=True)
    assert np.nanmax(np.abs(corr.to_numpy())) <= 1.00000001
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
    fig, ax = plt.subplots(figsize=(15, 15))
    fig.subplots_adjust(left=.23, right=.88, bottom=.22, top=.90)
    cmap = plt.get_cmap('RdBu_r').copy(); cmap.set_bad('#dddddd')
    im = ax.imshow(corr, cmap=cmap, vmin=-1, vmax=1, interpolation='nearest')
    labels = [LABELS.get(c,c) for c in order]
    ax.set_xticks(range(55), labels, rotation=90, fontsize=9)
    ax.set_yticks(range(55), labels, fontsize=9)
    ax.tick_params(length=0, pad=3)
    start = 0
    for i,(name,cols) in enumerate(GROUPS.items(),1):
        end = start + len(cols)
        if start:
            ax.axhline(start-.5,color='#333333',lw=.8)
            ax.axvline(start-.5,color='#333333',lw=.8)
        mid = (start+end-1)/2
        ax.text(mid,1.012,str(i),transform=blended_transform_factory(ax.transData,ax.transAxes),ha='center',va='bottom',fontsize=11,fontweight='bold')
        ax.text(-.19,mid,str(i),transform=blended_transform_factory(ax.transAxes,ax.transData),ha='center',va='center',fontsize=11,fontweight='bold')
        start=end
    cb=fig.colorbar(im,ax=ax,fraction=.035,pad=.025,shrink=.8)
    cb.set_label('Pearson correlation (r)',fontsize=11)
    names=list(GROUPS)
    for i,name in enumerate(names):
        fig.text(.23+(i//4)*.36,.165-(i%4)*.019,f'{i+1}. {name}',fontsize=11)
    for ext in ('pdf','png'):
        path=OUT / f'correlation_heatmap_grouped.{ext}'
        fig.savefig(path,dpi=600,bbox_inches='tight',pad_inches=.15)
        print('Saved:',path)
    plt.close(fig)

if __name__ == '__main__':
    main()
