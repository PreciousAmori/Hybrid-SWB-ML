# src/preprocessing_LOSO.py
# Whole-site holdout -> save ML-ready matrices + plot CV groups
# Plug-in version: supports standardized_grouped merged dataset column names.
#
# Key design:
# - "year" is the canonical grouping key (required)
# - "Year" is the year FEATURE for modeling (kept in X)
# - We drop "year" from predictors to avoid duplicate year columns in X

from __future__ import annotations

from pathlib import Path
import os
import json
import pandas as pd
from sklearn.impute import SimpleImputer


# =========================
# PATHS / SETTINGS
# =========================
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
DATA_DIR = PROJECT_ROOT / "data"
PROCESSED_DIR = DATA_DIR / "processed"

DATA_FILE = Path(os.getenv("DATA_FILE", str(DATA_DIR / "TRAINING_MASTER_FINAL.parquet"))).resolve()

LOSO_SITE = os.getenv("LOSO_SITE", "").strip().lower()
if LOSO_SITE not in {"brule", "irt", "vri", "northplatte", "scal"}:
    raise ValueError("Set LOSO_SITE to a valid site identifier.")

# Canonical target after aliasing
TARGET = os.getenv("TARGET", "SWD_obs")

# Columns not used as predictors (canonical names after mapping)
# IMPORTANT: drop "year" (grouping key) so that only "Year" remains as the year feature.
DROP_ALWAYS = [
    "date", "site_id", "plot_id", "Yield_kg_ha", TARGET, "SWD_mm", "SWD_obs",
    "Source_File", "Field", "Year_from_name",
    "year",  # grouping key only; keep "Year" as feature
]

USE_MECH_FEATURES = os.getenv("USE_MECH_FEATURES", "1").strip().lower() in {"1", "true", "yes"}
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
MODE = "hybrid" if USE_MECH_FEATURES else "pure"
OUT_DIR = PROCESSED_DIR / "ml_ready_loso" / LOSO_SITE / MODE
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Optional: write row-key metadata (helpful for debugging/model diagnostics)
WRITE_ROW_META = os.getenv("WRITE_ROW_META", "0").strip().lower() in {"1", "true", "yes"}


def normalize_schema(df: pd.DataFrame) -> pd.DataFrame:
    """
    Accept either canonical schema or standardized_grouped merged schema.

    standardized_grouped -> canonical:
      Field -> site_id
      Year_from_name -> year
      Plot_ID -> plot_id
      Date -> date

    Then ensure:
      - year exists (Int64)
      - Year exists as modeling feature (Int64)
    """
    rename = {}

    # Map standardized_grouped columns to canonical keys
    if "site_id" not in df.columns and "Field" in df.columns:
        rename["Field"] = "site_id"
    if "year" not in df.columns and "Year_from_name" in df.columns:
        rename["Year_from_name"] = "year"
    if "plot_id" not in df.columns and "Plot_ID" in df.columns:
        rename["Plot_ID"] = "plot_id"
    if "date" not in df.columns and "Date" in df.columns:
        rename["Date"] = "date"

    if rename:
        df = df.rename(columns=rename)

    # Clean key types
    if "site_id" in df.columns:
        df["site_id"] = df["site_id"].astype("string").str.strip().str.lower()

    if "plot_id" in df.columns:
        df["plot_id"] = df["plot_id"].astype("string").str.strip()

    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce").dt.floor("D")

    # Ensure grouping year exists
    if "year" in df.columns:
        df["year"] = pd.to_numeric(df["year"], errors="coerce").astype("Int64")
        # If year missing but date exists, derive
        if df["year"].isna().any() and "date" in df.columns:
            miss = df["year"].isna() & df["date"].notna()
            df.loc[miss, "year"] = df.loc[miss, "date"].dt.year.astype("Int64")

    # Ensure Year feature exists and is numeric
    # Rule: we keep "Year" as predictor feature.
    if "Year" not in df.columns:
        if "year" in df.columns:
            df["Year"] = df["year"]
    if "Year" in df.columns:
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce").astype("Int64")

    return df

# =========================
# FEATURE ENGINEERING HELPERS
# =========================
SAVI_SENSOR_BY_SITE_YEAR = {
    ("brule", 2016): "sentinel",
    ("brule", 2017): "sentinel",
}

def add_savi_sensor_indicator(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds savi_is_sentinel based on site_id + year.
    Must run BEFORE you drop site_id.
    """
    if "savi_is_sentinel" in df.columns:
        # keep existing if already present
        df["savi_is_sentinel"] = pd.to_numeric(df["savi_is_sentinel"], errors="coerce").fillna(0).astype("int8")
        return df

    if ("site_id" not in df.columns) or ("year" not in df.columns):
        return df  # can't compute

    df["savi_is_sentinel"] = 0

    # build lookup set for sentinel pairs
    sentinel_pairs = {
        (str(s).strip().lower(), int(y))
        for (s, y), sensor in SAVI_SENSOR_BY_SITE_YEAR.items()
        if str(sensor).strip().lower() == "sentinel"
    }

    sid = df["site_id"].astype("string").str.strip().str.lower()
    yr = pd.to_numeric(df["year"], errors="coerce").astype("Int64")

    is_sentinel = [(a, int(b)) in sentinel_pairs if pd.notna(b) else False for a, b in zip(sid.tolist(), yr.tolist())]
    df.loc[pd.Index(df.index)[is_sentinel], "savi_is_sentinel"] = 1

    df["savi_is_sentinel"] = df["savi_is_sentinel"].astype("int8")
    return df

def move_col_next_to(df: pd.DataFrame, col: str, anchor: str, after: bool = True) -> pd.DataFrame:
    """
    Move `col` to be immediately after (after=True) or before (after=False) `anchor`.
    If col/anchor missing, returns df unchanged.
    """
    if col not in df.columns or anchor not in df.columns:
        return df

    cols = list(df.columns)
    cols.remove(col)

    a_idx = cols.index(anchor)
    insert_at = a_idx + 1 if after else a_idx
    cols.insert(insert_at, col)

    return df[cols]

# =========================
# MAIN LOGIC
# =========================
def main() -> None:
    print("PROJECT_ROOT:", PROJECT_ROOT)
    print("DATA_FILE    :", DATA_FILE)
    print("OUT_DIR      :", OUT_DIR)
    print("TARGET       :", TARGET)
    print("LOSO_SITE    :", LOSO_SITE)
    print("RANDOM_STATE :", RANDOM_STATE)
    print("USE_MECH_FEATURES:", USE_MECH_FEATURES)
    print("WRITE_ROW_META:", WRITE_ROW_META)

    if not DATA_FILE.exists():
        raise FileNotFoundError(f"DATA_FILE not found: {DATA_FILE}")

    # Load
    df = pd.read_parquet(DATA_FILE) if DATA_FILE.suffix.lower() == ".parquet" else pd.read_csv(DATA_FILE)

    # Normalize schema to canonical names + ensure year/Year
    df = normalize_schema(df)
    df = add_savi_sensor_indicator(df)

    # Place savi_is_sentinel next to SAVI/DSAVI (grouping consistency)
    # Prefer after SAVI; if SAVI missing, try DSAVI.
    if "SAVI" in df.columns:
        df = move_col_next_to(df, "savi_is_sentinel", "SAVI", after=True)
    elif "DSAVI" in df.columns:
        df = move_col_next_to(df, "savi_is_sentinel", "DSAVI", after=True)
    
    # ---- Target aliasing (canonicalize names) ----
    # If merged dataset uses SWD_mm, convert to SWD_obs
    if "SWD_obs" not in df.columns and "SWD_mm" in df.columns:
        df = df.rename(columns={"SWD_mm": "SWD_obs"})

    # Optional: align mechanistic naming too
    if "SWD_mech" not in df.columns and "SWD_mech_mm" in df.columns:
        df = df.rename(columns={"SWD_mech_mm": "SWD_mech"})

    required = {"site_id", "plot_id", "year", "date", TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df[TARGET] = pd.to_numeric(df[TARGET], errors="coerce")
    if df[["site_id", "plot_id", "year", "date", TARGET]].isna().any().any():
        raise ValueError("Missing keys or targets in master dataset.")
    expected = {"brule", "irt", "vri", "northplatte", "scal"}
    if set(df.site_id.unique()) != expected:
        raise ValueError(f"Unexpected site identifiers: {df.site_id.unique()}")
    df_ext = df.loc[df.site_id == LOSO_SITE].copy()
    df_train = df.loc[df.site_id != LOSO_SITE].copy()
    assert set(df_ext.site_id) == {LOSO_SITE}
    assert set(df_train.site_id) == expected - {LOSO_SITE}
    assert len(df_train) + len(df_ext) == len(df)
    groups_train = (df_train.site_id.astype(str) + "__" +
                    df_train.year.astype(str) + "__" +
                    df_train.plot_id.astype(str)).reset_index(drop=True)
    external_site_years = [(LOSO_SITE, int(y)) for y in sorted(df_ext.year.unique())]

    # -------------------------
    # Build X
    # -------------------------
    drop_cols = set(DROP_ALWAYS)

    # Exclude redundant mechanistic variables from both models
    drop_cols.update(c for c in df_train.columns if c.lower() in {"cf", "swd_mech_no_dp"})

    # Exclude mechanistic predictors for the pure ML model
    if not USE_MECH_FEATURES:
        mech_cols = {"swd_mech", "swd_mech_mm", "swd_prev", "swd_prev_mm",
                    "taw", "taw_mm", "ro_cn", "dp"}

        drop_cols.update(c for c in df_train.columns if c.lower() in mech_cols)

    if df.duplicated(["site_id", "year", "plot_id", "date"]).any():
        raise ValueError("Duplicate plot-day keys found.")

    partitions = {"train": df_train, "test_external": df_ext}
    features = [c for c in df_train.columns if c not in drop_cols]
    X_train = df_train[features]
    non_numeric = [c for c in features if not pd.api.types.is_numeric_dtype(X_train[c])]
    if non_numeric:
        raise TypeError(f"Non-numeric predictors: {non_numeric}")

    # Fit only on training records; remove entirely missing training features.
    features = [c for c in features if X_train[c].notna().any()]
    imp = SimpleImputer(strategy="median").fit(df_train[features])
    key_cols = ["site_id", "plot_id", "date", "year", "Year"]

    for name, part in partitions.items():
        if part.empty:
            continue
        X_raw = part[features].reset_index(drop=True)
        X_ready = pd.DataFrame(imp.transform(X_raw), columns=features)
        X_ready.to_parquet(OUT_DIR / f"X_{name}.parquet", index=False)
        part[[TARGET]].to_parquet(OUT_DIR / f"y_{name}.parquet", index=False)
        part[key_cols].to_parquet(OUT_DIR / f"keys_{name}.parquet", index=False)
        if name == "train":
            # Use raw predictors for fold-specific imputation during CV.
            X_raw.to_parquet(OUT_DIR / "X_train_raw.parquet", index=False)
        if WRITE_ROW_META:
            part[key_cols].to_parquet(OUT_DIR / f"rows_{name}_meta.parquet", index=False)
        print(f"{name}: {X_ready.shape}")

    groups_train.to_frame("group").to_parquet(OUT_DIR / "groups_train.parquet", index=False)

    meta = {
        "project_root": str(PROJECT_ROOT),
        "data_file": str(DATA_FILE),
        "target": TARGET,
        "use_mech_features": USE_MECH_FEATURES,
        "external_site_years": external_site_years,
        "loso_site": LOSO_SITE,
        "test_size": 0,
        "cal_size": 0,
        "n_calibration": 0,
        "random_state": RANDOM_STATE,
        "n_train": len(df_train),
        "n_internal_test": 0,
        "n_external_test": len(df_ext),
        "n_features": len(features),
        "feature_columns": features,
        "imputer": {"strategy": "median"},
        "grouping": "site_id__year__plot_id",
        "notes": {
            "grouping_year_column": "year",
            "year_feature_column": "Year",
            "dropped_from_X": sorted([c for c in drop_cols if c in df.columns]),
        },
    }
    (OUT_DIR / "preprocessing_meta.json").write_text(json.dumps(meta, indent=2))

    print("\nPreprocessing complete.")
    print("Saved to      :", OUT_DIR)
    print("Year feature present?", "Year" in features)


if __name__ == "__main__":
    main()