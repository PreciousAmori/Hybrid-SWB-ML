"""Descriptive LOSO distribution diagnostics; no model fitting."""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
READY = ROOT / "data/processed/ml_ready_loso"
OUT = ROOT / "results/loso/domain_shift"
FIG = OUT / "figures"
FIG.mkdir(parents=True, exist_ok=True)
SITES = ["brule", "irt", "vri", "northplatte", "scal"]
GROUPS = {
    "Target": ["SWD_obs"],
    "Hydrologic": ["SWD_mech", "SWD_prev_mm", "DP", "RO_CN", "ETa_SIMS"],
    "Soil": ["AWC", "FC", "WP", "pct_clay", "pct_sand", "pct_silt", "pct_om", "Ksat_um_s"],
    "Weather": ["Precip_mm", "ETref_mm", "T_high_C", "T_low_C", "SolarRad_MJ_m2_d", "RelHum_pct", "WindSpeed_m_s"],
    "Crop": ["SAVI", "DSAVI", "Cum_GDD_base10_Cd", "DAP"],
    "Management": ["Irrigation_mm", "Cum_Irrigation_mm", "N_kg_ha"],
}
KEYS = ["site_id", "year", "plot_id", "date"]
master = pd.read_parquet(ROOT / "data/TRAINING_MASTER_FINAL.parquet")
master = master.rename(columns={"Field":"site_id", "Year_from_name":"year",
    "Plot_ID":"plot_id", "Date":"date", "SWD_mm":"SWD_obs", "SWD_mech_mm":"SWD_mech"})

def normalize(d):
    d = d.copy()
    d["site_id"] = d["site_id"].astype(str).str.strip().str.lower()
    d["plot_id"] = d["plot_id"].astype(str).str.strip()
    d["year"] = pd.to_numeric(d["year"], errors="raise").astype(int)
    d["date"] = pd.to_datetime(d["date"], errors="raise").dt.normalize()
    assert not d[KEYS].isna().any().any()
    assert not d.duplicated(KEYS).any(), "Duplicate keys"
    return d

master = normalize(master)
assert set(master.site_id) == set(SITES)
rows, hydro, datasets = [], [], {}
for site in SITES:
    folder = READY / site / "hybrid"
    train = master.loc[master.site_id != site].copy()
    test = master.loc[master.site_id == site].copy()
    for label, frame in [("train", train), ("test_external", test)]:
        keys = normalize(pd.read_parquet(folder / f"keys_{label}.parquet"))
        expected = pd.MultiIndex.from_frame(frame[KEYS])
        actual = pd.MultiIndex.from_frame(keys[KEYS])
        assert len(expected) == len(actual) and expected.difference(actual).empty, (site, label)
        y = pd.read_parquet(folder / f"y_{label}.parquet").iloc[:, 0].to_numpy(float)
        aligned = keys[KEYS].merge(frame[KEYS+["SWD_obs"]], on=KEYS, validate="one_to_one")
        np.testing.assert_allclose(aligned.SWD_obs, y, atol=1e-8, rtol=0)
    datasets[site] = (train, test)
    for group, variables in GROUPS.items():
        for var in variables:
            if var not in master:
                print(f"Unavailable variable: {var}")
                continue
            a = pd.to_numeric(train[var], errors="coerce").replace([np.inf,-np.inf], np.nan)
            b = pd.to_numeric(test[var], errors="coerce").replace([np.inf,-np.inf], np.nan)
            x, z = a.dropna(), b.dropna()
            r = dict(site=site, group=group, variable=var,
                     train_n=len(x), test_n=len(z),
                     train_missing_pct=100*a.isna().mean(), test_missing_pct=100*b.isna().mean())
            if len(x) and len(z):
                sd = np.sqrt((x.var(ddof=0)+z.var(ddof=0))/2)
                lo, hi = x.quantile([.01,.99])
                r.update(train_mean=x.mean(), test_mean=z.mean(), train_sd=x.std(), test_sd=z.std(),
                         train_median=x.median(), test_median=z.median(),
                         train_p01=lo, train_p99=hi, test_p01=z.quantile(.01), test_p99=z.quantile(.99),
                         smd=(z.mean()-x.mean())/sd if sd>0 else np.nan,
                         outside_train_range_pct=100*((z<x.min())|(z>x.max())).mean(),
                         outside_train_p01_p99_pct=100*((z<lo)|(z>hi)).mean())
            rows.append(r)
    for label, frame in [("development",train),("held_out",test)]:
        y, pred = frame.SWD_obs.to_numpy(float), frame.SWD_mech.to_numpy(float)
        valid = np.isfinite(y)&np.isfinite(pred)
        y,pred=y[valid],pred[valid]
        err=y-pred
        hydro.append(dict(site=site, partition=label, n=len(y), reference_mean=y.mean(),
                          reference_sd=y.std(ddof=1), mechanistic_mean=pred.mean(),
                          rmse=np.sqrt(np.mean(err**2)), mae=np.mean(abs(err)),
                          bias_y_minus_yhat=err.mean(),
                          r2=1-np.sum(err**2)/np.sum((y-y.mean())**2) if y.std()>0 else np.nan,
                          pearson_r=np.corrcoef(y,pred)[0,1] if y.std()>0 and pred.std()>0 else np.nan))
    print(f"{site}: verified {len(train):,} development and {len(test):,} held-out records")

df=pd.DataFrame(rows)
df["abs_smd"]=df["smd"].abs()
df["missing_pct_difference"]=df.test_missing_pct-df.train_missing_pct
df.to_csv(OUT/"domain_shift_statistics.csv",index=False)
pd.DataFrame(hydro).to_csv(OUT/"mechanistic_relationships.csv",index=False)
summary=df.groupby(["site","group"],sort=False).agg(
    mean_abs_smd=("abs_smd","mean"), max_abs_smd=("abs_smd","max"),
    mean_outside_range_pct=("outside_train_range_pct","mean"),
    mean_outside_central_range_pct=("outside_train_p01_p99_pct","mean"),
    n_valid_smd=("smd","count")).reset_index()
summary.to_csv(OUT/"domain_shift_group_summary.csv",index=False)
df.sort_values(["site","abs_smd"],ascending=[True,False]).groupby("site").head(10).to_csv(
    OUT/"largest_distribution_shifts.csv",index=False)

def save(fig,name):
    fig.tight_layout()
    for ext in ["png","pdf"]:
        fig.savefig(FIG/f"{name}.{ext}",dpi=300,bbox_inches="tight")
    plt.close(fig)

order=[v for vs in GROUPS.values() for v in vs if v in master]
for col,name,label,cmap in [
    ("smd","domain_shift_heatmap","Signed standardized mean difference","RdBu_r"),
    ("outside_train_p01_p99_pct","predictor_range_heatmap","Outside development 1st–99th percentile (%)","viridis"),
    ("missing_pct_difference","missingness_heatmap","Held-out minus development missingness (percentage points)","RdBu_r")]:
    mat=df.pivot(index="variable",columns="site",values=col).reindex(index=order,columns=SITES)
    fig,ax=plt.subplots(figsize=(8, max(6,len(order)*.28)))
    vals=mat.to_numpy(float)
    lim=max(1,np.nanmax(np.abs(vals))) if np.isfinite(vals).any() else 1
    im=ax.imshow(np.ma.masked_invalid(vals),aspect="auto",cmap=cmap,
                 vmin=-lim if cmap=="RdBu_r" else 0,vmax=lim if cmap=="RdBu_r" else 100)
    ax.set_xticks(range(len(SITES)),SITES,rotation=25,ha="right")
    ax.set_yticks(range(len(order)),order)
    fig.colorbar(im,ax=ax,label=label)
    save(fig,name)

fig,ax=plt.subplots(figsize=(8,4.5))
for site,(train,test) in datasets.items():
    for frame,style in [(train,"--"),(test,"-")]:
        x=np.sort(frame.SWD_obs.dropna().to_numpy())
        ax.plot(x,np.arange(1,len(x)+1)/len(x),style,label=f"{site} {'development' if style=='--' else 'held-out'}")
ax.set(xlabel="Reference SWD (mm)",ylabel="Empirical cumulative probability")
ax.legend(fontsize=7,ncol=2)
save(fig,"reference_swd_distributions")
print("\nLargest standardized shifts (descriptive):")
print(df.sort_values("abs_smd",ascending=False).groupby("site").head(5)[["site","variable","smd","outside_train_range_pct"]].to_string(index=False))
print(f"DOMAIN SHIFT ANALYSIS COMPLETE: {OUT}")
