"""Time-series visualization of calibrated SWD prediction intervals."""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from pathlib import Path

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
OUT = ROOT / "results/uncertainty/adaptive"

# Load calibrated external predictions
df = pd.read_csv(
    OUT / "intervals_external_U3_Asymmetric.csv",
    dtype={"plot_id": str},
    parse_dates=["date"]
)

df = df[df.site_id.str.lower() == "scal"].copy()
df["plot_id"] = df.plot_id.str.strip()
df = df.sort_values(["year", "plot_id", "date"])

# Original manuscript plot selection
main_plots = [
    (2022, "11"), (2022, "12"),
    (2022, "14"), (2022, "46"),
    (2022, "13"), (2022, "15"),
    (2023, "44"), (2022, "49")
]

all_plots = list(
    df[["year", "plot_id"]]
    .drop_duplicates()
    .itertuples(index=False, name=None)
)

supp_plots = [p for p in all_plots if p not in main_plots]

# Validate dataset
assert len(df) == 2900
assert len(all_plots) == 20
assert set(main_plots).issubset(all_plots)
assert not df.duplicated(["year", "plot_id", "date"]).any()
assert (df.upper >= df.lower).all()

df["covered"] = df.y_true.between(df.lower, df.upper)

# Consistent vertical axis across all panels
ymin = 25 * np.floor(
    min(df.lower.min(), df.y_true.min()) / 25
)

ymax = 25 * np.ceil(
    max(df.upper.max(), df.y_true.max()) / 25
)

plt.rcParams.update({
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
    "axes.spines.top": False,
    "axes.spines.right": False
})

# Plot-level uncertainty and prediction metrics
summary = []

for (year, plot), g in df.groupby(["year", "plot_id"]):

    residual = g.y_true - g.y_pred

    summary.append({
        "year": year,
        "plot_id": plot,
        "n": len(g),
        "PICP_pct": 100 * g.covered.mean(),
        "MPIW_mm": (g.upper - g.lower).mean(),
        "RMSE_mm": np.sqrt(np.mean(residual**2)),
        "MAE_mm": residual.abs().mean(),
        "Bias_mm": residual.mean(),
        "figure": "Main" if (year, plot) in main_plots
                  else "Supplementary"
    })

summary = pd.DataFrame(summary)

summary.to_csv(
    OUT / "plot_level_uncertainty_summary.csv",
    index=False
)

# Generate multi-panel time-series figures
def plot_timeseries(plots, filename):

    nrows = int(np.ceil(len(plots) / 2))

    fig, axes = plt.subplots(
        nrows, 2,
        figsize=(13, 2.8 * nrows),
        sharey=True
    )

    axes = axes.ravel()

    for i, (year, plot) in enumerate(plots):

        ax = axes[i]

        g = df[
            (df.year == year) &
            (df.plot_id == plot)
        ].sort_values("date")

        picp = 100 * g.covered.mean()
        mpiw = (g.upper - g.lower).mean()

        # Calibrated asymmetric prediction interval
        ax.fill_between(
            g.date, g.lower, g.upper,
            color="#7296B8", alpha=0.25,
            label="Predictive interval (nominal 95%)"
        )

        # Hybrid RF prediction
        ax.plot(
            g.date, g.y_pred,
            color="#1f77b4", linewidth=1.6,
            label="Predicted SWD"
        )

        # Measurement-informed reference SWD
        ax.plot(
            g.date, g.y_true,
            color="#ff7f0e", linewidth=1.5,
            linestyle="--",
            label="Reference SWD"
        )

        ax.set_title(
            f"({chr(97 + i)}) SCAL {year} | Plot {plot}",
            loc="left"
        )

        ax.text(
            0.02, 0.96,
            f"PICP: {picp:.1f}%\nMPIW: {mpiw:.1f} mm",
            transform=ax.transAxes,
            va="top", fontsize=9,
            bbox=dict(
                facecolor="white",
                edgecolor="none",
                alpha=0.8
            )
        )

        ax.set_ylim(ymin, ymax)
        ax.set_ylabel("SWD (mm)")
        ax.set_xlabel("Date")

        ax.xaxis.set_major_locator(mdates.MonthLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))

        ax.grid(alpha=0.2, linestyle="--")

    for ax in axes[len(plots):]:
        ax.set_visible(False)

    # Shared legend
    handles, labels = axes[0].get_legend_handles_labels()

    fig.legend(
        handles, labels,
        loc="upper center",
        ncol=3, frameon=False
    )

    fig.tight_layout(rect=[0, 0, 1, 0.96])

    for ext in ["png", "pdf"]:
        fig.savefig(
            OUT / f"{filename}.{ext}",
            dpi=400, bbox_inches="tight"
        )

    plt.close(fig)


# Main and supplementary figures
plot_timeseries(main_plots, "uncertainty_timeseries_main")
plot_timeseries(supp_plots, "uncertainty_timeseries_supplementary")

print("\nPLOT-LEVEL UNCERTAINTY PERFORMANCE")
print(summary.round(3).to_string(index=False))

print("\nTotal observations:", len(df))
print("Total plots:", len(all_plots))
print("Main figure plots:", len(main_plots))
print("Supplementary figure plots:", len(supp_plots))

print("\nUNCERTAINTY VISUALIZATION COMPLETE:", OUT)