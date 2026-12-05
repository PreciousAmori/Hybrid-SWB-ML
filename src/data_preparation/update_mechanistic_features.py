# ============================================================
# COMPARE AND UPDATE MECHANISTIC SWB FEATURES
# ============================================================

from pathlib import Path
import os
import re
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ============================================================
# 1. PATHS AND SETTINGS
# ============================================================

base_dir = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
data_dir = base_dir / "data" / "historical"
swb_dir = base_dir / "data" / "swb_outputs"
data_dir.mkdir(parents=True, exist_ok=True)
results_dir = base_dir / "results" / "data_preparation"

results_dir.mkdir(parents=True, exist_ok=True)

master_file = data_dir / "TRAINING_MERGED_grouped_intersection.csv"

output_file = data_dir / "TRAINING_MERGED_grouped_intersection_revised"

tolerance = 1e-6

# Original master column: revised SWB column
feature_map = {
    "SWD_mech_mm": "SWD",
    "SWD_prev_mm": "SWD_prev",
    "CF": "CF",
    "DP": "DP",
    "RO_CN": "RO_CN"
}

# ============================================================
# 2. STANDARDIZE PLOT IDENTIFIERS FOR MATCHING
# ============================================================

def standardize_plot_id(value, site):

    if pd.isna(value):
        return None

    value = str(value).strip().upper()
    value = re.sub(r"^PLOT\s*", "", value)

    if re.fullmatch(r"\d+(?:\.0+)?", value):
        value = str(int(value.split(".")[0]))

    if site.lower() == "northplatte":
        if re.fullmatch(r"11\d{3}", value):
            value = value[2:]

    match = re.fullmatch(r"([A-Z]+)(\d+)", value)

    if match:
        value = f"{match.group(1)}{int(match.group(2)):02d}"

    return value

# ============================================================
# 3. PERFORMANCE METRICS
# ============================================================

def calculate_metrics(observed, predicted):

    error = predicted - observed

    denominator = np.sum(
        (observed - observed.mean()) ** 2
    )

    return {
        "RMSE": np.sqrt(np.mean(error ** 2)),
        "MAE": np.mean(np.abs(error)),
        "Bias": np.mean(error),
        "R2": (
            1 - np.sum(error ** 2) / denominator
            if denominator > 0 else np.nan
        )
    }

# ============================================================
# 4. LOAD ORIGINAL MASTER DATASET
# ============================================================

master = pd.read_csv(
    master_file,
    dtype={"Plot_ID": str},
    low_memory=False
)

master["Date"] = pd.to_datetime(master["Date"])

revised = master.copy()

change_results = []
performance_results = []
comparison_records = []

print("Original master dataset:", master.shape)

# ============================================================
# 5. PROCESS EACH SITE-YEAR
# ============================================================

for (site, year), old in master.groupby(
    ["Field", "Year_from_name"]
):

    print(f"\nProcessing {site} {year}...")

    old = old.copy()
    old["_row_id"] = old.index

    swb_file = swb_dir / f"{site}_SWB_AWC{year}.csv"

    if not swb_file.exists():
        raise FileNotFoundError(swb_file)

    new = pd.read_csv(
        swb_file,
        dtype={"Plot_ID": str}
    )

    new["Date"] = pd.to_datetime(new["Date"])

    # Temporary matching identifiers
    old["match_id"] = old["Plot_ID"].apply(
        lambda x: standardize_plot_id(x, site)
    )

    new["match_id"] = new["Plot_ID"].apply(
        lambda x: standardize_plot_id(x, site)
    )

    # Check uniqueness
    keys = ["match_id", "Date"]

    if old.duplicated(keys).any():
        raise ValueError(f"Duplicate master keys: {site} {year}")

    if new.duplicated(keys).any():
        raise ValueError(f"Duplicate SWB keys: {site} {year}")

    # Rename revised variables for comparison
    new = new[
        keys + list(feature_map.values())
    ].rename(columns={
        source: f"{target}_new"
        for target, source in feature_map.items()
    })

    # Match original and revised records
    merged = old.merge(
        new,
        on=keys,
        how="left",
        validate="one_to_one",
        indicator=True
    )

    unmatched = (merged["_merge"] != "both").sum()

    print("Original records:", len(old))
    print("Matched records:", len(old) - unmatched)
    print("Unmatched records:", unmatched)

    if unmatched > 0:

        merged.loc[
            merged["_merge"] != "both",
            ["Field", "Year_from_name", "Plot_ID", "Date"]
        ].to_csv(
            results_dir / f"unmatched_{site}_{year}.csv",
            index=False
        )

        raise ValueError(
            f"Unmatched records found: {site} {year}"
        )

    # ========================================================
    # 6. QUANTIFY CHANGES IN MECHANISTIC VARIABLES
    # ========================================================

    for variable in feature_map:

        original_values = pd.to_numeric(
            merged[variable], errors="raise"
        )

        revised_values = pd.to_numeric(
            merged[f"{variable}_new"], errors="raise"
        )

        if not (
            np.isfinite(original_values).all()
            and np.isfinite(revised_values).all()
        ):
            raise ValueError(
                f"Missing or invalid values: {site} {year} {variable}"
            )

        difference = revised_values - original_values

        change_results.append({
            "Site": site,
            "Year": year,
            "Variable": variable,
            "N": len(difference),
            "Original_mean": original_values.mean(),
            "Revised_mean": revised_values.mean(),
            "Mean_difference": difference.mean(),
            "MAE_change": np.abs(difference).mean(),
            "RMSE_change": np.sqrt(np.mean(difference ** 2)),
            "Max_absolute_change": np.abs(difference).max(),
            "Percent_changed": (
                np.abs(difference) > tolerance
            ).mean() * 100
        })

        # Update only the corresponding master column
        revised.loc[
            merged["_row_id"], variable
        ] = revised_values.to_numpy()

    # ========================================================
    # 7. EVALUATE AGAINST REFERENCE SWD
    # ========================================================

    evaluation = merged[
        ["SWD_mm", "SWD_mech_mm", "SWD_mech_mm_new"]
    ].replace([np.inf, -np.inf], np.nan).dropna()

    if evaluation.empty:
        raise ValueError(f"No valid reference SWD: {site} {year}")

    observed = evaluation["SWD_mm"].to_numpy()

    for version, column in [
        ("Original", "SWD_mech_mm"),
        ("Revised", "SWD_mech_mm_new")
    ]:

        metrics = calculate_metrics(
            observed,
            evaluation[column].to_numpy()
        )

        performance_results.append({
            "Site": site,
            "Year": year,
            "Version": version,
            "N": len(evaluation),
            **metrics
        })

    # Save paired SWD records for plotting
    comparison = merged[
        [
            "Field", "Year_from_name", "Plot_ID", "Date",
            "SWD_mm", "SWD_mech_mm", "SWD_mech_mm_new"
        ]
    ].copy()

    comparison["SWD_difference"] = (
        comparison["SWD_mech_mm_new"]
        - comparison["SWD_mech_mm"]
    )

    comparison_records.append(comparison)

# ============================================================
# 8. VALIDATE AND SAVE RESULTS
# ============================================================

unchanged_columns = [
    c for c in master.columns if c not in feature_map
]

assert revised.shape == master.shape
assert revised[unchanged_columns].equals(
    master[unchanged_columns]
)

changes = pd.DataFrame(change_results)
performance = pd.DataFrame(performance_results)
comparison = pd.concat(comparison_records, ignore_index=True)

changes.to_csv(
    results_dir / "mechanistic_change_summary.csv",
    index=False
)

performance.to_csv(
    results_dir / "mechanistic_performance_comparison.csv",
    index=False
)

comparison.to_csv(
    results_dir / "SWD_paired_comparison.csv",
    index=False
)

revised.to_csv(
    output_file.with_suffix(".csv"),
    index=False
)

revised.to_parquet(
    output_file.with_suffix(".parquet"),
    index=False
)

# ============================================================
# 9. VISUALIZE SWD DIFFERENCES ACROSS SITE-YEARS
# ============================================================

comparison["Site_year"] = (
    comparison["Field"]
    + " "
    + comparison["Year_from_name"].astype(str)
)

fig, ax = plt.subplots(figsize=(15, 6))

comparison.boxplot(
    column="SWD_difference",
    by="Site_year",
    ax=ax,
    grid=False,
    showfliers=False
)

ax.axhline(0, color="black", linestyle="--")
ax.set_title("Changes in Mechanistic SWD Across Site-Years")
ax.set_ylabel("Revised − Original SWD (mm)")
ax.set_xlabel("")
plt.suptitle("")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()

plt.savefig(
    results_dir / "SWD_difference_boxplot.png",
    dpi=300
)

plt.close()

# ============================================================
# 10. COMPARE ORIGINAL AND REVISED PERFORMANCE
# ============================================================

performance["Site_year"] = (
    performance["Site"]
    + " "
    + performance["Year"].astype(str)
)

for metric in ["RMSE", "MAE", "Bias", "R2"]:

    pivot = performance.pivot(
        index="Site_year",
        columns="Version",
        values=metric
    )[["Original", "Revised"]]

    ax = pivot.plot(
        kind="bar",
        figsize=(15, 6),
        color=["gray", "steelblue"],
        edgecolor="black"
    )

    ax.set_title(f"Original vs Revised Mechanistic SWB: {metric}")
    ax.set_ylabel(metric if metric == "R2" else f"{metric} (mm)")
    ax.set_xlabel("")
    ax.axhline(0, color="black", linewidth=0.8)
    ax.grid(axis="y", alpha=0.3)

    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()

    plt.savefig(
        results_dir / f"Performance_comparison_{metric}.png",
        dpi=300
    )

    plt.close()

# ============================================================
# 11. ORIGINAL VS REVISED SWD SCATTERPLOTS
# ============================================================

fig, axes = plt.subplots(2, 5, figsize=(20, 9))

for ax, (site_year, group) in zip(
    axes.flat,
    comparison.groupby("Site_year")
):

    x = group["SWD_mech_mm"]
    y = group["SWD_mech_mm_new"]

    limit = max(x.max(), y.max()) * 1.05

    ax.scatter(x, y, s=8, alpha=0.3)
    ax.plot([0, limit], [0, limit], "k--")

    ax.set_xlim(0, limit)
    ax.set_ylim(0, limit)
    ax.set_aspect("equal", adjustable="box")
    ax.set_title(site_year)
    ax.set_xlabel("Original SWD (mm)")
    ax.set_ylabel("Revised SWD (mm)")

plt.tight_layout()

plt.savefig(
    results_dir / "Original_vs_Revised_SWD.png",
    dpi=300
)

plt.close()

# ============================================================
# 12. FINAL SUMMARY
# ============================================================

print("\n" + "=" * 60)
print("PROCESSING COMPLETED")
print("=" * 60)

print("Original dataset:", master.shape)
print("Revised dataset:", revised.shape)

print("\nSWD change summary:")

print(
    changes.loc[
        changes["Variable"] == "SWD_mech_mm",
        [
            "Site", "Year", "Mean_difference",
            "MAE_change", "RMSE_change", "Percent_changed"
        ]
    ].round(2).to_string(index=False)
)

print("\nPerformance comparison:")
print(performance.round(3).to_string(index=False))

print("\nRevised dataset saved to:", output_file)
print("Results saved to:", results_dir)