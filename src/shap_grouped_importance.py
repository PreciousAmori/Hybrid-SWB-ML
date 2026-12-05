"""Grouped SHAP importance for the hybrid model."""

import os
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / "results/shap/full_hybrid"

df = pd.read_csv(OUT / "shap_global_importance.csv")

groups = {
    "Mechanistic hydrology": [
        "SWD_mech", "SWD_prev_mm", "DP", "RO_CN"
    ],
    "Crop & temporal": [
        "DAP", "Cum_GDD_base10_Cd",
        "GDD_base10_Cd", "GDD_base4p4_Cd",
        "Year", "DOY", "Month", "Week", "Day",
        "unix_ts", "cos_DOY", "sin_DOY"
    ],
    "Meteorological": [
        "Precip_mm", "ETref_mm", "Cum_ETref_mm",
        "RelHum_pct", "WindSpeed_m_s", "SolarRad_MJ_m2_d",
        "SoilTemp_C_10cm", "T_high_C", "T_low_C"
    ],
    "Soil properties": [
        "pct_clay", "pct_sand", "pct_silt", "pct_om",
        "Ksat_um_s", "AWC", "FC", "WP"
    ],
    "Topographic properties": [
        "Elev_m", "Slope_deg", "TWI"
    ],
    "Spatial location": [
        "Easting", "Northing"
    ],
    "Remote sensing": [
        "SAVI", "DSAVI", "ETa_SIMS",
        "VV_median_dB", "VH_median_dB",
        "VV_median_last_dB", "VH_median_last_dB",
        "VVVH_last_dB", "dVV_median_obs_dB",
        "dVH_median_obs_dB", "SAR_obs",
        "SAR_days_since", "savi_is_sentinel"
    ],
    "Management": [
        "Irrigation_mm", "Cum_Irrigation_mm",
        "N_kg_ha", "Days_Since_Fert"
    ]
}

# Assign predictors to groups
mapping = {f: g for g, features in groups.items() for f in features}

df["group"] = df.feature_raw.map(mapping)

assert df.group.notna().all(), (
    f"Unassigned predictors: {df.loc[df.group.isna(), 'feature_raw'].tolist()}"
)

# Aggregate importance
summary = df.groupby("group").agg(
    n_features=("feature_raw", "count"),
    mean_abs_shap_sum=("mean_abs_shap", "sum")
).reset_index()

summary["importance_pct"] = (
    100 * summary.mean_abs_shap_sum /
    summary.mean_abs_shap_sum.sum()
)

summary = summary.sort_values("importance_pct", ascending=False)

summary.to_csv(OUT / "shap_grouped_importance.csv", index=False)
df.to_csv(OUT / "shap_feature_group_mapping.csv", index=False)

# Plot grouped importance
fig, ax = plt.subplots(figsize=(8, 6))

colors = [
    "#27866C" if g == "Mechanistic hydrology" else "#7296B8"
    for g in summary.group
]

bars = ax.barh(summary.group, summary.importance_pct, color=colors)
ax.bar_label(bars, fmt="%.1f%%", padding=4)
ax.invert_yaxis()
ax.set_xlabel("Relative SHAP importance (%)")
ax.set_xlim(0, summary.importance_pct.max() * 1.2)
ax.spines[["top", "right"]].set_visible(False)

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"shap_grouped_importance.{ext}",
                dpi=400, bbox_inches="tight")

plt.close(fig)

print(summary.round(3).to_string(index=False))
print("\nTotal predictors:", summary.n_features.sum())
print("Total importance (%):", summary.importance_pct.sum())
print("\nGROUPED SHAP ANALYSIS COMPLETE:", OUT)