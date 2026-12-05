from __future__ import annotations

import sys
import yaml
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# Repository root for portable path resolution
PROJECT_ROOT = Path(__file__).resolve().parents[1]


# =============================
# Utility Functions
# =============================

def compute_runoff_scs_cn(df: pd.DataFrame, precip_col: str, CN: float) -> np.ndarray:
    """SCS-CN runoff (mm/day)."""
    S = (25400.0 / CN) - 254.0
    Ia = 0.2 * S
    P = pd.to_numeric(df[precip_col], errors="coerce").to_numpy()
    Q = np.where(P <= Ia, 0.0, ((P - Ia) ** 2) / (P + 0.8 * S))
    Q = np.where(np.isfinite(Q), Q, 0.0)
    return Q


def compute_root_depth_m(dap: np.ndarray, zr_min_m: float, zr_max_m: float, zr_days_to_max: int,
                         shape: str = "linear") -> np.ndarray:
    """
    Effective rooting depth (m) as function of days after planting (DAP).
    DAP < 0 is clipped to 0 (pre-plant).
    """
    dap = np.asarray(dap, dtype=float)
    dap = np.clip(dap, 0, None)

    if zr_days_to_max <= 0:
        return np.full_like(dap, zr_max_m, dtype=float)

    if shape.lower() == "linear":
        frac = np.clip(dap / float(zr_days_to_max), 0.0, 1.0)
        return zr_min_m + (zr_max_m - zr_min_m) * frac

    raise ValueError(f"Unsupported zr_shape: {shape}. Use 'linear'.")


def compute_taw_mm(df: pd.DataFrame, cfg: dict, date_col: str) -> pd.Series:
    """
    Compute TAW (mm) using:
      - FC/WP (vol/vol) + root depth, OR
      - AWC + root depth
    """
    taw_cfg = cfg["taw"]
    soil_cfg = cfg["soil"]

    planting_date = pd.to_datetime(taw_cfg["planting_date"])
    dap = (df[date_col] - planting_date).dt.days.to_numpy()

    zr = compute_root_depth_m(
        dap=dap,
        zr_min_m=float(taw_cfg["zr_min_m"]),
        zr_max_m=float(taw_cfg["zr_max_m"]),
        zr_days_to_max=int(taw_cfg["zr_days_to_max"]),
        shape=str(taw_cfg.get("zr_shape", "linear")),
    )

    method = taw_cfg["method"].lower()

    if method == "fc_wp_rootdepth":
        fc = pd.to_numeric(df[soil_cfg["fc_col"]], errors="coerce").to_numpy()
        wp = pd.to_numeric(df[soil_cfg["wp_col"]], errors="coerce").to_numpy()

        # AWC as volumetric fraction (m3/m3)
        awc_v = fc - wp
        awc_v = np.where(np.isfinite(awc_v), awc_v, np.nan)
        awc_v = np.clip(awc_v, 0, None)

        # TAW (mm) = 1000 * (FC-WP) * Zr(m)
        taw_mm = 1000.0 * awc_v * zr
        return pd.Series(taw_mm, index=df.index)

    if method == "awc_rootdepth":
        awc = pd.to_numeric(df[soil_cfg["awc_col"]], errors="coerce").to_numpy()
        awc_units = str(soil_cfg.get("awc_units", "mm_per_m")).lower()

        if awc_units == "mm_per_m":
            # TAW (mm) = (mm/m) * Zr(m)
            taw_mm = awc * zr
        elif awc_units == "mm_per_mm":
            # mm/mm is equivalent to (FC-WP) volumetric fraction; convert like above
            taw_mm = 1000.0 * awc * zr
        else:
            raise ValueError("awc_units must be one of: mm_per_m, mm_per_mm")

        taw_mm = np.where(np.isfinite(taw_mm), taw_mm, np.nan)
        taw_mm = np.clip(taw_mm, 0, None)
        return pd.Series(taw_mm, index=df.index)

    raise ValueError(f"Unsupported TAW method: {taw_cfg['method']}")


def compute_swb_for_one_plot(df_plot: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """
    Compute bucket SWB for ONE plot, sequentially by date.

    Uses:
      ET = cfg["columns"]["eta"]  (OpenET/SIMS ETa, mm/day)
      P  = cfg["columns"]["precip"] (mm/day)
      I  = cfg["columns"]["irrigation"] (mm/day)
      RO = RO_CN (mm/day)
      TAW (mm)
    """
    df_plot = df_plot.copy()

    cols = cfg["columns"]
    eta_col = cols["eta"]
    precip_col = cols["precip"]
    irr_col = cols["irrigation"]

    swd_prev = float(cfg["soil_water_balance"]["swd_init"])

    SWD_prev_list, CF_list, DP_list, SWD_list = [], [], [], []

    for _, row in df_plot.iterrows():
        ET = float(row[eta_col])
        P = float(row[precip_col])
        I = float(row[irr_col])
        RO = float(row["RO_CN"])
        TAW = float(row["TAW"])

        # Provisional depletion balance (mm)
        CF = swd_prev + ET + RO - P - I

        if CF >= 0:
            DP = 0.0
            SWD = min(CF, TAW)
        else:
            DP = -CF
            SWD = 0.0

        SWD_prev_list.append(swd_prev)
        CF_list.append(CF)
        DP_list.append(DP)
        SWD_list.append(SWD)

        swd_prev = SWD

    df_plot["SWD_prev"] = SWD_prev_list
    df_plot["CF"] = CF_list
    df_plot["DP"] = DP_list
    df_plot["SWD"] = SWD_list

    return df_plot


# =============================
# Main Pipeline
# =============================

def run_pipeline(config_path: str) -> None:
    with open(PROJECT_ROOT / config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # -------- Load data
    df = pd.read_csv(PROJECT_ROOT / cfg["input_csv"])
    df.columns = df.columns.str.strip()

    cols = cfg["columns"]
    plot_col = cols["plot"]
    date_col = cols["date"]

    # Ensure required columns exist
    required = [plot_col, date_col, cols["precip"], cols["irrigation"], cols["eta"]]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in CSV: {missing}")

    # Parse dates
    df[date_col] = pd.to_datetime(df[date_col], errors="coerce")
    df = df.dropna(subset=[date_col]).copy()

    # Coerce numeric flux columns
    for c in [cols["precip"], cols["irrigation"], cols["eta"]]:
        df[c] = pd.to_numeric(df[c], errors="coerce")

    # -------- YAML-driven modeling window filter (Jan 1 → Sep 30, etc.)
    filt = cfg.get("filters", {})
    date_start = filt.get("date_start", None)
    date_end = filt.get("date_end", None)

    if date_start:
        date_start = pd.to_datetime(date_start)
        df = df[df[date_col] >= date_start].copy()

    if date_end:
        date_end = pd.to_datetime(date_end)
        df = df[df[date_col] <= date_end].copy()

    # Sort for group operations
    df = df.sort_values([plot_col, date_col]).reset_index(drop=True)

    # -------- Runoff
    CN = float(cfg["runoff"]["CN"])
    df["RO_CN"] = compute_runoff_scs_cn(df, cols["precip"], CN)

    # -------- TAW
    # --- TAW (mechanistic): root depth × soil AWC
    df["TAW"] = compute_taw_mm(df, cfg, date_col)
    if df["TAW"].isna().any():
        nbad = int(df["TAW"].isna().sum())
        print(f"Warning: {nbad} rows have NaN TAW (missing/invalid soil inputs).")

    # -------- SWB per plot
    results = []
    for pid, df_plot in df.groupby(plot_col, sort=False):
        df_plot = df_plot.sort_values(date_col)
        results.append(compute_swb_for_one_plot(df_plot, cfg))

    df_out = pd.concat(results, ignore_index=True)

    # -------- Save full modeled window output
    output_path = PROJECT_ROOT / cfg["output_csv"]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df_out.to_csv(output_path, index=False)
    print("Saved full output:", output_path)

    # -------- Optional analysis-only export (e.g., planting onward)
    if filt.get("export_analysis_only", False):
        analysis_start = pd.to_datetime(filt["analysis_start"])
        analysis_end = pd.to_datetime(filt.get("analysis_end")) if filt.get("analysis_end") else None

        df_analysis = df_out[df_out[date_col] >= analysis_start].copy()
        if analysis_end is not None:
            df_analysis = df_analysis[df_analysis[date_col] <= analysis_end].copy()

        analysis_out = PROJECT_ROOT / filt["analysis_output_csv"]
        analysis_out.parent.mkdir(parents=True, exist_ok=True)
        df_analysis.to_csv(analysis_out, index=False)
        print("Saved analysis-only output:", analysis_out)

    # -------- Optional Plot
    plotting = cfg.get("plotting", {})
    if plotting.get("make_plot", False):
        plot_id = plotting["plot_id"]
        dfp = df_out[df_out[plot_col] == plot_id].copy()
        dfp = dfp.sort_values(date_col)

        fig, axs = plt.subplots(3, 1, figsize=(16, 10), sharex=True)

        axs[0].plot(dfp[date_col], dfp[cols["eta"]], label="ETa (OpenET/SIMS)")
        axs[0].plot(dfp[date_col], dfp[cols["precip"]], label="Precip")
        axs[0].plot(dfp[date_col], dfp[cols["irrigation"]], label="Irrigation")
        axs[0].plot(dfp[date_col], dfp["RO_CN"], label="Runoff")
        axs[0].legend(); axs[0].grid(True)

        axs[1].plot(dfp[date_col], dfp["TAW"], label="TAW")
        axs[1].plot(dfp[date_col], dfp["SWD"], label="SWD")
        axs[1].legend(); axs[1].grid(True)

        axs[2].plot(dfp[date_col], dfp["DP"], label="DP")
        axs[2].legend(); axs[2].grid(True)

        axs[2].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m-%d"))
        fig.tight_layout()

        png_path = PROJECT_ROOT / plotting["output_png"].format(plot_id=plot_id)
        png_path.parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(png_path, dpi=300, bbox_inches="tight")
        plt.show()
        print("Saved plot:", png_path)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        print("Usage: python src/mechanistic_swb.py configs/<config.yaml>")
        sys.exit(1)

    run_pipeline(sys.argv[1])
