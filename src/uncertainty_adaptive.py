"""Prediction-conditioned conformal uncertainty analysis."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
PRED = ROOT / "results/preds_model_eval"
OUT = ROOT / "results/uncertainty/adaptive"
OUT.mkdir(parents=True, exist_ok=True)

ALPHA = 0.05
BINS = [-np.inf, 50, 100, np.inf]
LABELS = ["Low", "Moderate", "High"]

data = {
    split: pd.read_csv(
        PRED / f"preds_{split}_full_hybrid_RF.csv"
    )
    for split in ["calibration", "internal", "external"]
}

# Finite-sample conformal quantile
def conformal_q(scores, alpha):
    scores = np.sort(np.asarray(scores))
    k = int(np.ceil((len(scores) + 1) * (1 - alpha)))
    return scores[k - 1] if k <= len(scores) else np.inf

# Assign predicted and reference SWD categories
for df in data.values():
    df["residual"] = df.y_true - df.y_pred
    df["pred_category"] = pd.cut(
        df.y_pred, BINS, labels=LABELS
    )
    df["ref_category"] = pd.cut(
        df.y_true, BINS, labels=LABELS
    )

# Calibration exclusively from calibration partition
cal = data["calibration"]

q_global = conformal_q(cal.residual.abs(), ALPHA)

thresholds = []

for category, g in cal.groupby("pred_category", observed=True):

    thresholds.append({
        "category": category,
        "n_calibration": len(g),
        "q_symmetric": conformal_q(g.residual.abs(), ALPHA),
        "q_lower": conformal_q(-g.residual, ALPHA / 2),
        "q_upper": conformal_q(g.residual, ALPHA / 2)
    })

thresholds = pd.DataFrame(thresholds).set_index("category")

assert set(thresholds.index) == set(LABELS)
assert np.isfinite(thresholds.to_numpy()).all()

thresholds.to_csv(OUT / "calibration_thresholds.csv")

print("\nCALIBRATION THRESHOLDS")
print(thresholds.round(3).to_string())

# Evaluation metrics
def metrics(df):
    return {
        "n": len(df),
        "PICP": df.covered.mean(),
        "MPIW_mm": (df.upper - df.lower).mean(),
        "below_pct": 100 * (df.y_true < df.lower).mean(),
        "above_pct": 100 * (df.y_true > df.upper).mean()
    }

overall, conditional = [], []

methods = [
    "U1_Global",
    "U2_Conditional",
    "U3_Asymmetric"
]

for split, original in data.items():

    for method in methods:

        df = original.copy()

        if method == "U1_Global":
            df["lower"] = df.y_pred - q_global
            df["upper"] = df.y_pred + q_global

        elif method == "U2_Conditional":
            q = df.pred_category.map(
                thresholds.q_symmetric
            ).astype(float)

            df["lower"] = df.y_pred - q
            df["upper"] = df.y_pred + q

        else:
            ql = df.pred_category.map(
                thresholds.q_lower
            ).astype(float)

            qu = df.pred_category.map(
                thresholds.q_upper
            ).astype(float)

            df["lower"] = df.y_pred - ql
            df["upper"] = df.y_pred + qu

        assert (df.upper >= df.lower).all()

        df["covered"] = (
            (df.y_true >= df.lower) &
            (df.y_true <= df.upper)
        )

        overall.append({
            "method": method,
            "dataset": split,
            **metrics(df)
        })

        for category, g in df.groupby(
            "ref_category", observed=True
        ):
            conditional.append({
                "method": method,
                "dataset": split,
                "SWD_category": category,
                **metrics(g)
            })

        df.to_csv(
            OUT / f"intervals_{split}_{method}.csv",
            index=False
        )

overall = pd.DataFrame(overall)
conditional = pd.DataFrame(conditional)

overall.to_csv(OUT / "uncertainty_comparison.csv", index=False)
conditional.to_csv(OUT / "coverage_by_SWD.csv", index=False)

# External coverage comparison
plot_df = conditional[
    conditional.dataset == "external"
].pivot(
    index="SWD_category",
    columns="method",
    values="PICP"
).reindex(LABELS)

ax = (100 * plot_df[methods]).plot.bar(
    figsize=(9, 5),
    color=["#7296B8", "#27866C", "#C18A46"],
    width=0.75
)

ax.axhline(95, color="black", linestyle="--",
           label="Nominal 95%")

ax.set_ylabel("Prediction interval coverage (%)")
ax.set_xlabel("Reference SWD category")
ax.set_ylim(0, 110)
ax.tick_params(axis="x", rotation=0)
ax.spines[["top", "right"]].set_visible(False)

for bars in ax.containers:
    ax.bar_label(bars, fmt="%.1f", padding=3)

ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16),
          ncol=2)

plt.tight_layout()

for ext in ["png", "pdf"]:
    plt.savefig(
        OUT / f"external_coverage_comparison.{ext}",
        dpi=400, bbox_inches="tight"
    )

plt.close()

print("\nOVERALL UNCERTAINTY COMPARISON")
print(overall.round(4).to_string(index=False))

print("\nEXTERNAL COVERAGE BY SWD CATEGORY")
print(
    conditional[conditional.dataset == "external"]
    .round(4).to_string(index=False)
)

print("\nADAPTIVE UNCERTAINTY ANALYSIS COMPLETE:", OUT)