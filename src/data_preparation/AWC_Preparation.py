
import os
import re
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from openpyxl import load_workbook


# ============================================================
# 1. SITE CONFIGURATION
# ============================================================

site = os.getenv("SWB_SITE", "Brule")
year = int(os.getenv("SWB_YEAR", "2017"))

ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[2])).resolve()
base_dir = ROOT / "data" / "raw" / site / str(year)
output_dir = ROOT / "data" / "historical" / site / str(year)
output_dir.mkdir(parents=True, exist_ok=True)

swb_file = base_dir / os.getenv("SWB_WORKBOOK", f"SWB {year} {site} (Corn).xlsx")
input_csv = base_dir / os.getenv("SWB_FORCING_FILE", f"{site}_ET_irr_precip{year}.csv")

output_csv = output_dir / f"{site}_ET_irr_precip_AWC{year}.csv"
awc_csv = output_dir / f"{site}{year}_Plot_AWC.csv"
figure_file = output_dir / f"{site}{year}_Plot_AWC.png"

awc_cell = "Q2"
exclude_unmatched = True
reference_awc = 100.0  # Set to None if not applicable

for file in [swb_file, input_csv]:
    if not file.exists():
        raise FileNotFoundError(f"File not found: {file}")


# ============================================================
# 2. STANDARDIZE PLOT IDENTIFIERS
# ============================================================

def standardize_plot_id(value):
    if pd.isna(value):
        return None

    value = str(value).strip().upper()

    # Remove SCAL worksheet prefix: Plot 11 -> 11
    value = re.sub(r"^PLOT\s*", "", value)

    if not value:
        return None

    # North Platte: 11301 -> 301
    if site.lower() == "northplatte" and re.fullmatch(r"11\d{3}", value):
        value = value[2:]

    # Numeric IDs: 301.0 -> 301
    if re.fullmatch(r"\d+(?:\.0+)?", value):
        return str(int(value.split(".")[0]))

    # Alphanumeric IDs: B1 -> B01, P1 -> P01
    match = re.fullmatch(r"([A-Z]+)(\d+)", value)
    if match:
        return f"{match.group(1)}{int(match.group(2)):02d}"

    return value

# ============================================================
# 3. LOAD DAILY INPUT DATA
# ============================================================

df = pd.read_csv(input_csv, dtype={"Plot_ID": str})
df.columns = df.columns.str.strip()

forcing_cols = ["ETa_SIMS", "I", "Precip"]
required = ["Plot_ID", "Date"] + forcing_cols

missing = [c for c in required if c not in df.columns]
if missing:
    raise ValueError(f"Missing required columns: {missing}")

df["Plot_ID"] = df["Plot_ID"].apply(standardize_plot_id)
df["Date"] = pd.to_datetime(df["Date"], errors="raise")

for col in forcing_cols:
    df[col] = pd.to_numeric(df[col], errors="raise")

if df[required].isna().any().any():
    raise ValueError("Missing values in required columns.")

if df.duplicated(["Plot_ID", "Date"]).any():
    raise ValueError("Duplicate plot-date records detected.")

expected_plots = set(df["Plot_ID"])

print("\nOriginal input dataset:")
print("Records:", len(df))
print("Plots:", len(expected_plots))
print("Start date:", df["Date"].min())
print("End date:", df["Date"].max())


# ============================================================
# 4. EXTRACT PLOT-SPECIFIC AWC
# ============================================================

print("\nExtracting plot-specific AWC...")

wb = load_workbook(swb_file, data_only=True, read_only=True)

awc_records = []

try:
    for sheet_name in wb.sheetnames:

        plot_id = standardize_plot_id(sheet_name)

        # Automatically match worksheets to CSV plot IDs
        if plot_id not in expected_plots:
            continue

        awc_vol = wb[sheet_name][awc_cell].value

        try:
            awc_vol = float(awc_vol)
        except (TypeError, ValueError):
            raise ValueError(f"Invalid AWC in {sheet_name}: {awc_vol}")

        if not 0 < awc_vol <= 1:
            raise ValueError(f"AWC outside valid range: {plot_id}")

        awc_records.append({
            "Plot_ID": plot_id,
            "AWC_vol": awc_vol,
            "AWC": awc_vol * 1000
        })

finally:
    wb.close()

if not awc_records:
    raise ValueError("No plot-specific AWC records extracted.")

df_awc = pd.DataFrame(awc_records).sort_values("Plot_ID")

if df_awc["Plot_ID"].duplicated().any():
    raise ValueError("Duplicate plot IDs in AWC dataset.")

print("\nExtracted AWC values:")
print(df_awc.to_string(index=False))
print("Number of extracted plots:", len(df_awc))


# ============================================================
# 5. MERGE AWC WITH DAILY INPUT DATA
# ============================================================

df = df.drop(columns=["AWC", "AWC_vol"], errors="ignore")

df_merged = df.merge(
    df_awc, on="Plot_ID", how="left", validate="many_to_one"
)

missing_awc = df_merged.loc[
    df_merged["AWC"].isna(), "Plot_ID"
].unique()

if len(missing_awc):
    print("\nPlots with missing AWC:", missing_awc.tolist())

    if exclude_unmatched:
        df_merged = df_merged.dropna(subset=["AWC"]).copy()
    else:
        raise ValueError("Unmatched plots detected.")

if df_merged.empty:
    raise ValueError("No matched records remain.")

print("\nAWC merge completed:")
print("Matched records:", len(df_merged))
print("Excluded records:", len(df) - len(df_merged))
print("Matched plots:", df_merged["Plot_ID"].nunique())


# ============================================================
# 6. SAVE OUTPUTS AND SUMMARY STATISTICS
# ============================================================

df_merged = df_merged.sort_values(["Plot_ID", "Date"])

df_merged.to_csv(output_csv, index=False, date_format="%Y-%m-%d")
df_awc.to_csv(awc_csv, index=False)

mean_awc = df_awc["AWC"].mean()

print("\nAWC summary statistics (mm/m):")
print(df_awc["AWC"].describe())

print("\nUpdated dataset preview:")
print(df_merged.head(10).to_string(index=False))

print("\nUpdated CSV:", output_csv)
print("AWC lookup table:", awc_csv)


# ============================================================
# 7. VISUALIZE PLOT-SPECIFIC AWC
# ============================================================

fig, ax = plt.subplots(figsize=(14, 6))

ax.bar(df_awc["Plot_ID"], df_awc["AWC"],
       color="steelblue", edgecolor="black", linewidth=0.5)

ax.axhline(mean_awc, color="red", linestyle="--",
           label=f"Mean AWC = {mean_awc:.1f} mm/m")

if reference_awc is not None:
    ax.axhline(reference_awc, color="black", linestyle=":",
               label=f"Original equivalent AWC = {reference_awc:.1f} mm/m")

ax.set_xlabel("Plot ID", fontsize=12)
ax.set_ylabel("Available Water Capacity (mm/m)", fontsize=12)
ax.set_title(f"Plot-specific Available Water Capacity - {site} {year}",
             fontsize=15, fontweight="bold")

ax.tick_params(axis="x", rotation=45)
ax.grid(axis="y", linestyle="--", alpha=0.3)
ax.legend()

plt.tight_layout()
plt.savefig(figure_file, dpi=300, bbox_inches="tight")
plt.show()

print("\nFigure saved:", figure_file)
print("AWC DATA PREPARATION COMPLETED SUCCESSFULLY.")
