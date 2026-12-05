"""SHAP analysis of the CV-selected model."""

import os
import json
import joblib
import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Configuration
ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
READY = Path(os.getenv("READY_DIR", ROOT / "data/processed/ml_ready_hybrid"))
RESULTS = Path(os.getenv("RESULTS_DIR", ROOT / "results"))
TAG = os.getenv("RUN_TAG", "hybrid")

N_SAMPLE = int(os.getenv("SHAP_SAMPLE_N", "3000"))
TOP_N = int(os.getenv("SHAP_TOP_N", "20"))
SEED = int(os.getenv("RANDOM_STATE", "42"))

OUT = RESULTS / "shap" / f"full_{TAG}"
OUT.mkdir(parents=True, exist_ok=True)

# Load CV-selected model
meta = json.loads(
    (RESULTS / f"full_{TAG}_best_model_meta.json").read_text()
)

model_path = Path(meta["best_model_path"])
model = joblib.load(model_path)

# Load and sample raw training predictors
X = pd.read_parquet(READY / "X_train_raw.parquet")
Xs = X.sample(n=min(N_SAMPLE, len(X)), random_state=SEED)

# Apply fitted preprocessing pipeline
if hasattr(model, "steps"):
    estimator = model.steps[-1][1]
    Xs = pd.DataFrame(
        model[:-1].transform(Xs),
        columns=Xs.columns,
        index=Xs.index
    )
else:
    estimator = model

print("Model:", model_path.name)
print("Training observations:", len(X))
print("SHAP sample:", len(Xs))
print("Predictors:", Xs.shape[1])

# Calculate SHAP values
explainer = shap.TreeExplainer(estimator)
sv = explainer.shap_values(Xs)

# Verify SHAP additivity
np.testing.assert_allclose(
    sv.sum(axis=1) + float(np.asarray(explainer.expected_value).item()),
    estimator.predict(Xs.to_numpy() if not hasattr(estimator, "feature_names_in_") else Xs),
    rtol=1e-4, atol=1e-3
)

# Publication-friendly feature labels
labels = {
    "SWD_mech": "Mechanistic SWD",
    "SWD_prev_mm": "Previous-day mechanistic SWD",
    "DP": "Deep percolation",
    "RO_CN": "Runoff",
    "ETa_SIMS": "SIMS ETa",
    "Cum_GDD_base10_Cd": "Cumulative GDD",
    "Cum_ETref_mm": "Cumulative reference ET",
    "Cum_Irrigation_mm": "Cumulative irrigation",
    "ETref_mm": "Reference ET",
    "DAP": "Days after planting",
    "DOY": "Day of year",
    "Precip_mm": "Precipitation",
    "Irrigation_mm": "Irrigation",
    "N_kg_ha": "Nitrogen rate",
    "AWC": "Available water capacity",
    "FC": "Field capacity",
    "WP": "Wilting point",
    "pct_clay": "Clay content",
    "pct_sand": "Sand content",
    "pct_silt": "Silt content",
    "pct_om": "Organic matter",
    "Ksat_um_s": "Hydraulic conductivity",
    "Elev_m": "Elevation",
    "Slope_deg": "Slope",
    "TWI": "Topographic wetness index",
    "SoilTemp_C_10cm": "Soil temperature (10 cm)",
    "RelHum_pct": "Relative humidity",
    "T_high_C": "Maximum temperature",
    "T_low_C": "Minimum temperature",
    "WindSpeed_m_s": "Wind speed",
    "SolarRad_MJ_m2_d": "Solar radiation",
    "Days_Since_Fert": "Days since fertilization",
    "VV_median_dB": "VV backscatter",
    "VH_median_dB": "VH backscatter",
    "VV_median_last_dB": "VV backscatter (last)",
    "VH_median_last_dB": "VH backscatter (last)",
    "VVVH_last_dB": "VV–VH difference",
    "dVV_median_obs_dB": "ΔVV",
    "dVH_median_obs_dB": "ΔVH",
    "SAR_obs": "SAR acquisition flag",
    "SAR_days_since": "Days since SAR",
    "savi_is_sentinel": "Optical sensor indicator",
    "unix_ts": "Unix timestamp"
}

Xp = Xs.rename(columns=labels)

plt.rcParams.update({
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.spines.top": False,
    "axes.spines.right": False
})

def save_fig(name):
    plt.tight_layout()
    for ext in ["png", "pdf"]:
        plt.savefig(OUT / f"{name}.{ext}",
                    dpi=400, bbox_inches="tight")
    plt.close()

# 1. SHAP beeswarm
shap.summary_plot(sv, Xp, max_display=TOP_N, show=False)
save_fig("shap_summary_beeswarm")

# 2. Global feature importance
shap.summary_plot(
    sv, Xp, plot_type="bar",
    max_display=TOP_N, show=False
)
plt.xlabel("Mean |SHAP value| (mm)")
save_fig("shap_global_importance")

# 3. Dependence plots
interactions = {
    "SWD_mech": "SAVI",
    "Cum_ETref_mm": "SWD_mech",
    "ETa_SIMS": "SAVI",
    "SAVI": "SWD_mech",
    "SWD_prev_mm": "Easting",
    "VV_median_dB": "SAVI",
    "VH_median_dB": "SAVI"
}

for feature, interaction in interactions.items():
    if feature in Xs.columns:
        shap.dependence_plot(
            Xs.columns.get_loc(feature),
            sv, Xp,
            interaction_index=(
                Xs.columns.get_loc(interaction)
                if interaction in Xs.columns else "auto"
            ),
            show=False
        )
        save_fig(f"shap_dependence_{feature}")

# 4. Ranked feature importance
importance = pd.DataFrame({
    "feature_raw": Xs.columns,
    "feature_label": Xp.columns,
    "mean_abs_shap": np.abs(sv).mean(axis=0)
}).sort_values("mean_abs_shap", ascending=False)

importance["importance_pct"] = (
    100 * importance.mean_abs_shap /
    importance.mean_abs_shap.sum()
)

importance.to_csv(OUT / "shap_global_importance.csv", index=False)

# 5. Save run metadata
metadata = {
    "model_path": str(model_path),
    "algorithm": type(estimator).__name__,
    "dataset": str(READY),
    "n_train": len(X),
    "n_shap_sample": len(Xs),
    "n_features": Xs.shape[1],
    "random_state": SEED
}

(OUT / "shap_run_meta.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nTop 20 predictors:")
print(importance.head(20).round(4).to_string(index=False))
print("\nSHAP ANALYSIS COMPLETE:", OUT)