"""Residual analysis for independent SCAL evaluation."""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
PREDS = ROOT / "results/preds_model_eval"
OUT = ROOT / "results/residual_analysis"
OUT.mkdir(parents=True, exist_ok=True)

files = {
    "M1 - SWB": "preds_external_full_mechanistic_SWB.csv",
    "M2 - XGB": "preds_external_full_pure_XGB.csv",
    "M3 - RF": "preds_external_full_hybrid_RF.csv"
}

KEYS = ["site_id", "year", "plot_id", "date"]
results = []

fig, axes = plt.subplots(1, 3, figsize=(12, 4), sharey=True)

for ax, (model, file) in zip(axes, files.items()):

    df = pd.read_csv(PREDS / file).sort_values(KEYS).reset_index(drop=True)

    if model == "M1 - SWB":
        reference = df[KEYS + ["y_true"]].copy()
    else:
        pd.testing.assert_frame_equal(df[KEYS], reference[KEYS])
        np.testing.assert_allclose(df.y_true, reference.y_true)

    df["residual"] = df.y_true - df.y_pred

    df["SWD_level"] = pd.cut(
        df.y_true,
        bins=[-np.inf, 50, 100, np.inf],
        labels=["Low", "Moderate", "High"]
    )

    for level, g in df.groupby("SWD_level", observed=True):
        e = g.residual

        results.append({
            "Model": model,
            "SWD_level": level,
            "n": len(g),
            "RMSE": np.sqrt(np.mean(e**2)),
            "MAE": np.mean(abs(e)),
            "Bias": e.mean(),
            "Residual_SD": e.std()
        })

    ax.scatter(df.y_true, df.residual, s=8, alpha=0.25)
    ax.axhline(0, color="black", linestyle="--")
    ax.set_title(model)
    ax.set_xlabel("Reference SWD (mm)")

axes[0].set_ylabel("Residual (reference − prediction, mm)")

fig.tight_layout()

for ext in ["png", "pdf"]:
    fig.savefig(OUT / f"residual_comparison.{ext}", dpi=300)

plt.close(fig)

summary = pd.DataFrame(results)
summary.to_csv(OUT / "residual_summary.csv", index=False)

print(summary.round(3).to_string(index=False))
print("\nRESIDUAL ANALYSIS COMPLETE:", OUT)