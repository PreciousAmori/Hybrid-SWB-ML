"""Split conformal prediction intervals for the hybrid RF model."""

import os
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
PRED = ROOT / "results/preds_model_eval"
OUT = ROOT / "results/uncertainty"
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
MODEL = "RF"

# Load saved predictions
data = {
    split: pd.read_csv(
        PRED / f"preds_{split}_full_hybrid_{MODEL}.csv"
    )
    for split in ["calibration", "internal", "external"]
}

# Validate predictions and partition independence
keys = ["site_id", "year", "plot_id", "date"]
key_sets = {}

for split, df in data.items():
    assert not df.duplicated(keys).any(), split
    assert np.isfinite(df[["y_true", "y_pred"]]).all().all(), split
    key_sets[split] = set(df[keys].itertuples(index=False, name=None))

assert key_sets["calibration"].isdisjoint(key_sets["internal"])
assert key_sets["calibration"].isdisjoint(key_sets["external"])
assert key_sets["internal"].isdisjoint(key_sets["external"])

# Conformal calibration
cal = data["calibration"]
scores = np.abs(cal.y_true - cal.y_pred).to_numpy()

n = len(scores)
k = int(np.ceil((n + 1) * (1 - ALPHA)))
q = np.sort(scores)[k - 1] if k <= n else np.inf

print("Model:", MODEL)
print("Calibration observations:", n)
print("Nominal coverage:", 1 - ALPHA)
print("Conformal quantile (mm):", round(q, 3))
print("Prediction interval width (mm):", round(2 * q, 3))

# Uncertainty evaluation
def metrics(df):
    return {
        "n": len(df),
        "PICP": df.covered.mean(),
        "MPIW_mm": (df.upper - df.lower).mean(),
        "below_interval_pct": 100 * (df.y_true < df.lower).mean(),
        "above_interval_pct": 100 * (df.y_true > df.upper).mean()
    }

overall, conditional = [], []

for split, df in data.items():

    df["lower"] = df.y_pred - q
    df["upper"] = df.y_pred + q

    df["covered"] = (
        (df.y_true >= df.lower) &
        (df.y_true <= df.upper)
    )

    df["SWD_category"] = pd.cut(
        df.y_true,
        bins=[-np.inf, 50, 100, np.inf],
        labels=["Low", "Moderate", "High"]
    )

    overall.append({"dataset": split, **metrics(df)})

    for category, group in df.groupby("SWD_category", observed=True):
        conditional.append({
            "dataset": split,
            "SWD_category": category,
            **metrics(group)
        })

    df.to_csv(OUT / f"intervals_{split}.csv", index=False)

overall = pd.DataFrame(overall)
conditional = pd.DataFrame(conditional)

overall.to_csv(OUT / "uncertainty_summary.csv", index=False)
conditional.to_csv(OUT / "uncertainty_by_SWD.csv", index=False)

# Coverage by SWD category
plot_df = conditional[
    conditional.dataset.isin(["internal", "external"])
].pivot(index="SWD_category", columns="dataset", values="PICP")

plot_df = plot_df.reindex(["Low", "Moderate", "High"])

ax = (100 * plot_df[["internal", "external"]]).plot.bar(
    figsize=(8, 5),
    color=["#7296B8", "#27866C"],
    width=0.7
)

ax.axhline(95, color="black", linestyle="--", label="Nominal 95%")
ax.set_ylabel("Prediction interval coverage (%)")
ax.set_xlabel("Reference SWD category")
ax.set_ylim(0, 108)
ax.tick_params(axis="x", rotation=0)
ax.spines[["top", "right"]].set_visible(False)

for container in ax.containers:
    ax.bar_label(container, fmt="%.1f", padding=3)

ax.legend()
plt.tight_layout()

for ext in ["png", "pdf"]:
    plt.savefig(OUT / f"coverage_by_SWD.{ext}",
                dpi=400, bbox_inches="tight")

plt.close()

# Save calibration metadata
metadata = {
    "model": MODEL,
    "method": "Split conformal prediction",
    "alpha": ALPHA,
    "n_calibration": n,
    "quantile_rank": k,
    "conformal_quantile_mm": float(q),
    "interval_width_mm": float(2 * q)
}

(OUT / "uncertainty_metadata.json").write_text(
    json.dumps(metadata, indent=2)
)

print("\nOVERALL UNCERTAINTY PERFORMANCE")
print(overall.round(4).to_string(index=False))

print("\nCOVERAGE BY SWD CATEGORY")
print(conditional.round(4).to_string(index=False))

print("\nUNCERTAINTY ANALYSIS COMPLETE:", OUT)