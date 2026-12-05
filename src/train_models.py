# src/train_models.py
# Group-safe tuning (GroupKFold) -> retrain -> internal + external test
# Revision: full-feature ablation; fold-local imputation and CV-only selection
# RUN_TAG-aware: reads feature-selection outputs under permutation_cv/<RUN_TAG>/ and writes results to results/<FEATURE_MODE>_<RUN_TAG>.csv
#
# Upgrade: outputs CV mean + std (and fold-wise RMSE/R2) for the best tuned params.
#
# Minimal add-ons (DO NOT affect upstream/downstream):
#   - SAVE_MODEL_PREDS=1   -> saves per-model preds CSVs (internal/external)
#   - MAKE_MODEL_SCATTERS=1 -> saves per-model 1:1 scatter plots with metrics (internal/external)
# These create *additional* files only; existing outputs are unchanged.

from __future__ import annotations

from pathlib import Path
import os
import time
import json
import hashlib
import logging
import sklearn
import sys
import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import GroupKFold, ParameterSampler, ParameterGrid, cross_validate
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.base import clone
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# --- right after imports ---
import builtins
print = lambda *a, **k: builtins.print(*a, **{**k, "flush": True})

# Optional: XGBoost (only if installed)
try:
    from xgboost import XGBRegressor  # type: ignore
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# =========================
# PATHS / SETTINGS (portable)
# =========================
PROJECT_ROOT = Path(os.getenv("PROJECT_ROOT", Path(__file__).resolve().parents[1])).resolve()
READY_DIR = Path(os.getenv("READY_DIR", str(PROJECT_ROOT / "data" / "processed" / "ml_ready"))).resolve()
TARGET = os.getenv("TARGET", "SWD_obs").strip()

RUN_TAG = os.getenv("RUN_TAG", "").strip()
FEATURE_MODE = os.getenv("FEATURE_MODE", "full").strip().lower()  # full only

N_SPLITS = int(os.getenv("N_SPLITS", "5"))
N_ITER = int(os.getenv("N_ITER", "10"))
if N_ITER < 1:
    raise ValueError("N_ITER must be positive.")
RANDOM_STATE = int(os.getenv("RANDOM_STATE", "42"))
N_JOBS = int(os.getenv("N_JOBS", "5"))

OUT_RESULTS = Path(os.getenv("OUT_RESULTS", str(PROJECT_ROOT / "results"))).resolve()
OUT_MODELS = Path(os.getenv("OUT_MODELS", str(PROJECT_ROOT / "models"))).resolve()
OUT_RESULTS.mkdir(parents=True, exist_ok=True)
OUT_MODELS.mkdir(parents=True, exist_ok=True)

RUN_TAG_SAFE = RUN_TAG if RUN_TAG else "baseline"
OUT_STEM = f"{FEATURE_MODE}_{RUN_TAG_SAFE}"

SELECT_ON = "cv"

# -------------------------
# NEW (optional) outputs
# -------------------------
SAVE_MODEL_PREDS = os.getenv("SAVE_MODEL_PREDS", "1").strip().lower() in {"1", "true", "yes"}
MAKE_MODEL_SCATTERS = os.getenv("MAKE_MODEL_SCATTERS", "0").strip().lower() in {"1", "true", "yes"}

PLOTS_DIR = OUT_RESULTS / "plots_model_eval"
PREDS_DIR = OUT_RESULTS / "preds_model_eval"
if MAKE_MODEL_SCATTERS:
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
if SAVE_MODEL_PREDS:
    PREDS_DIR.mkdir(parents=True, exist_ok=True)

# Scatter knobs (optional)
SCATTER_MAX_POINTS = int(os.getenv("SCATTER_MAX_POINTS", "20000"))
SCATTER_ALPHA = float(os.getenv("SCATTER_ALPHA", "0.15"))
SCATTER_S = float(os.getenv("SCATTER_S", "8"))
SCATTER_DPI = int(os.getenv("SCATTER_DPI", "200"))

print("PROJECT_ROOT :", PROJECT_ROOT)
print("READY_DIR    :", READY_DIR)
print("TARGET       :", TARGET)
print("FEATURE_MODE :", FEATURE_MODE)
print("RUN_TAG      :", RUN_TAG if RUN_TAG else "(not set -> baseline)")
print("N_SPLITS     :", N_SPLITS)
print("N_ITER       :", N_ITER)
print("N_JOBS       :", N_JOBS)
print("OUT_RESULTS  :", OUT_RESULTS)
print("OUT_MODELS   :", OUT_MODELS)
print("SELECT_ON    :", SELECT_ON)
print("SAVE_MODEL_PREDS   :", SAVE_MODEL_PREDS)
print("MAKE_MODEL_SCATTERS:", MAKE_MODEL_SCATTERS)

# =========================
# Helpers
# =========================
def atomic_write_csv(df, path):
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)
    return path


def save_json(path, obj):
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


LEGACY_HASH = "1b8ccfc7c1b9e7a4be16a976324aee006445891eb112b54ffcbb60d277b24916"

# Explicit migration from the uploaded, previously executed script.
COMPATIBLE_HASHES = {'de496ff63d7e5adadd1e2dfefe9a4195e01143443a4ab9d84faea96c61d28231', '0047cc401ca39562708bd752465dcd3414e35e6a28d261b7bb9c069fb9e1b6b9'} | {LEGACY_HASH, '696e73c216004bcd58371b57b856bf73922b6bd15cede6ab889d47d268ad8a2e'}


def checkpoint_dir(name, estimator, param_dist, requested_budget):
    import xgboost
    root = PROJECT_ROOT / "checkpoints" / OUT_STEM / name
    manifest = root / "manifest.json"
    if requested_budget is None and not manifest.exists():
        if root.exists() and any(root.glob("*.json")):
            raise RuntimeError(f"Missing manifest: {root}")
        return None, []
    root.mkdir(parents=True, exist_ok=True)
    space = {f"model__{k}": v for k, v in param_dist.items()}
    grid = ParameterGrid(space)
    config = dict(target=TARGET, folds=N_SPLITS, seed=RANDOM_STATE,
                  estimator=repr(estimator),
                  versions=[sys.version, sklearn.__version__, np.__version__,
                            pd.__version__, xgboost.__version__, joblib.__version__],
                  script=digest(Path(__file__)),
                  outputs=[SAVE_MODEL_PREDS, MAKE_MODEL_SCATTERS, str(OUT_MODELS), str(OUT_RESULTS)],
                  inputs={p.name: digest(p) for p in sorted(READY_DIR.glob("*.parquet"))},
                  search_space=space)
    if manifest.exists():
        old = json.loads(manifest.read_text())
        candidates = old.pop("candidates")
        old_hash = old.pop("script")
        old_space = old.pop("search_space", None)
        current = {k: v for k, v in config.items() if k not in {"script", "search_space"}}
        if old != current or old_hash not in COMPATIBLE_HASHES | {config["script"]}:
            raise RuntimeError(f"Checkpoint configuration changed: {root}. Use a new RUN_TAG.")
        if old_space is not None and old_space != space:
            raise RuntimeError(f"Search space changed: {root}")
        if any(set(c) != set(space) or any(c[k] not in space[k] for k in space) for c in candidates):
            raise RuntimeError(f"Checkpoint candidates outside current search space: {root}")
        if len({json.dumps(c, sort_keys=True) for c in candidates}) != len(candidates):
            raise RuntimeError(f"Duplicate checkpoint candidates: {root}")
        budget = max(len(candidates), requested_budget or 0)
        if budget > len(grid):
            raise ValueError("N_ITER exceeds the search space.")
        # Random permutation of grid indices, independent of requested budget.
        # Preserve every legacy candidate, including the first 20 XGB trials.
        if budget > len(candidates):
            seen = {json.dumps(c, sort_keys=True) for c in candidates}
            for idx in np.random.default_rng(RANDOM_STATE).permutation(len(grid)):
                params = grid[int(idx)]
                key = json.dumps(params, sort_keys=True)
                if key not in seen:
                    candidates.append(params)
                    seen.add(key)
                if len(candidates) == budget:
                    break
    else:
        if any(root.glob("trial_*.json")) or (root / "complete.json").exists():
            raise RuntimeError(f"Missing manifest: {root}")
        if requested_budget > len(grid):
            raise ValueError("N_ITER exceeds the search space.")
        # Keep the original initial sampling method for new runs.
        candidates = list(ParameterSampler(space, n_iter=requested_budget, random_state=RANDOM_STATE))
    config["candidates"] = candidates
    if requested_budget is not None:
        save_json(manifest, config)
    return root, candidates


def archive_results():
    """Archive lightweight summaries once per distinct content; never replace history."""
    meta_path = OUT_RESULTS / f"{OUT_STEM}_best_model_meta.json"
    if not meta_path.exists():
        return
    meta = json.loads(meta_path.read_text())
    budgets = meta.get("n_iter_by_model")
    if budgets:
        label = "_".join(f"{m}{n:02d}" for m, n in sorted(budgets.items()))
    else:
        label = f"iter{int(meta['n_iter']):02d}"
    sources = [OUT_RESULTS / f"{OUT_STEM}{suffix}.csv" for suffix in ("", "_cv_folds")]
    if not all(p.exists() for p in sources):
        return
    signature = hashlib.sha256("".join(digest(p) for p in sources).encode()).hexdigest()[:12]
    stem = f"{OUT_STEM}_{label}_{signature}"
    dest = OUT_RESULTS / f"{stem}_best_model_meta.json"
    if dest.exists():
        return
    for source, suffix in zip(sources, ("", "_cv_folds")):
        df = pd.read_csv(source).drop(columns="model_path", errors="ignore")
        atomic_write_csv(df, OUT_RESULTS / f"{stem}{suffix}.csv")
    meta.pop("best_model_path", None)
    meta["paths"] = {"results_csv": str(OUT_RESULTS / f"{stem}.csv"),
                     "cv_folds_csv": str(OUT_RESULTS / f"{stem}_cv_folds.csv")}
    meta["historical_summary_only"] = True
    save_json(dest, meta)


def _require_exists(p: Path) -> None:
    if not p.exists():
        raise FileNotFoundError(f"Required file missing: {p}")

def _load_y(path: Path, target: str) -> pd.Series:
    ydf = pd.read_parquet(path)
    if target not in ydf.columns:
        raise ValueError(f"TARGET='{target}' not found in {path.name} columns: {list(ydf.columns)}")
    return pd.to_numeric(ydf[target], errors="coerce")

def _non_numeric_cols(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]

def load_xy_groups_for_mode(ready_dir, target, feature_mode, run_tag):
    if feature_mode != "full":
        raise ValueError("This revision supports FEATURE_MODE=full only.")
    X_train = pd.read_parquet(ready_dir / "X_train_raw.parquet")
    y_train = _load_y(ready_dir / "y_train.parquet", target)
    groups = pd.read_parquet(ready_dir / "groups_train.parquet")["group"]
    X_int = pd.read_parquet(ready_dir / "X_test_internal.parquet")[X_train.columns]
    y_int = _load_y(ready_dir / "y_test_internal.parquet", target)
    X_ext = pd.read_parquet(ready_dir / "X_test_external.parquet")[X_train.columns]
    y_ext = _load_y(ready_dir / "y_test_external.parquet", target)
    if not (len(X_train) == len(y_train) == len(groups)):
        raise ValueError("Training row mismatch.")
    if len(X_int) != len(y_int) or len(X_ext) != len(y_ext):
        raise ValueError("Test row mismatch.")
    if _non_numeric_cols(X_train):
        raise TypeError("Non-numeric training predictors.")
    return X_train, y_train, X_int, y_int, X_ext, y_ext, groups, list(X_train.columns), "full", None

def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    mae = float(mean_absolute_error(y_true, y_pred))
    r2 = float(r2_score(y_true, y_pred))
    return {"r2": r2, "rmse": rmse, "mae": mae}

# ---- NEW: bias/metrics for plots ----
def metrics_with_bias(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    resid = y_true - y_pred
    out = metrics(y_true, y_pred)
    out["bias"] = float(np.mean(resid))  # mean(y - yhat)
    out["n"] = int(len(y_true))
    return out

# ---- NEW: optional keys attach (safe no-op if missing) ----
def maybe_attach_keys(split: str, preds_df: pd.DataFrame) -> pd.DataFrame:
    """
    If keys_<split>.parquet exists in READY_DIR, prepend it to preds_df.
    Expected:
      keys_test_internal.parquet
      keys_test_external.parquet
    """
    key_map = {
        "internal": READY_DIR / "keys_test_internal.parquet",
        "external": READY_DIR / "keys_test_external.parquet",
    }
    kp = key_map.get(split)
    if kp is None or (not kp.exists()):
        raise FileNotFoundError(f"Missing prediction keys: {kp}")
    keys = pd.read_parquet(kp).reset_index(drop=True)
    if len(keys) != len(preds_df):
        raise ValueError(f"Key length mismatch: {split}")
    return pd.concat([keys, preds_df.reset_index(drop=True)], axis=1)

# ---- NEW: optional scatter ----
def scatter_1to1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
    max_points: int = 20000,
    seed: int = 42,
) -> dict[str, float]:
    import matplotlib.pyplot as plt

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    m = np.isfinite(y_true) & np.isfinite(y_pred)
    y_true = y_true[m]
    y_pred = y_pred[m]

    if max_points is not None and len(y_true) > max_points:
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(y_true), size=max_points, replace=False)
        y_true = y_true[idx]
        y_pred = y_pred[idx]

    met = metrics_with_bias(y_true, y_pred)

    vmin = float(np.nanmin(np.concatenate([y_true, y_pred])))
    vmax = float(np.nanmax(np.concatenate([y_true, y_pred])))
    pad = 0.03 * (vmax - vmin) if vmax > vmin else 1.0
    lo, hi = vmin - pad, vmax + pad

    plt.figure(figsize=(6.3, 6.0))
    plt.scatter(y_true, y_pred, s=SCATTER_S, alpha=SCATTER_ALPHA)
    plt.plot([lo, hi], [lo, hi], linewidth=1.5, label="1:1 line")
    plt.xlim(lo, hi)
    plt.ylim(lo, hi)

    txt = (
        f"n={met['n']}\n"
        f"R²={met['r2']:.3f}\n"
        f"RMSE={met['rmse']:.2f}\n"
        f"MAE={met['mae']:.2f}\n"
        f"Bias (y−ŷ)={met['bias']:.2f}"
    )
    plt.gca().text(
        0.03, 0.97, txt,
        transform=plt.gca().transAxes,
        va="top", ha="left",
        bbox=dict(boxstyle="round", facecolor="white", alpha=0.85, linewidth=0.0),
    )

    plt.xlabel("Reference SWD (mm)")
    plt.ylabel("Predicted SWD (mm)")
    plt.title(title)
    plt.legend(loc="lower right")
    plt.tight_layout()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=SCATTER_DPI)
    plt.close()

    return met

def build_models() -> dict[str, tuple[object, dict]]:
    models: dict[str, tuple[object, dict]] = {}

    models["RF"] = (
        RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1),
        {
            "n_estimators": [200, 300, 400],
            "max_depth": [None, 15, 20, 30],
            "min_samples_split": [2, 5, 10],
            "min_samples_leaf": [2, 4, 8],
            "max_features": ["sqrt", 0.3, 0.5],
            "max_samples": [0.7, 0.85, 1.0]
        },
    )

    models["GB"] = (
        GradientBoostingRegressor(random_state=RANDOM_STATE),
        {
            "n_estimators": [500, 800, 1200],
            "learning_rate": [0.02, 0.03, 0.05],
            "max_depth": [2, 3, 4],
            "subsample": [0.6, 0.7, 0.85],
            "min_samples_leaf": [2, 4, 8],
            "max_features": [None, 0.5, 0.8]
        },
    )

    if HAS_XGB:
        models["XGB"] = (
            XGBRegressor(
                random_state=RANDOM_STATE,
                n_jobs=1,
                objective="reg:squarederror",
                tree_method="hist",
            ),
            {
                "n_estimators": [800, 1200, 1500],
                "learning_rate": [0.02, 0.03, 0.05],
                "max_depth": [3, 4, 5, 6],
                "subsample": [0.7, 0.85, 1.0],
                "colsample_bytree": [0.5, 0.6, 0.8],
                "min_child_weight": [3, 5, 10],
                "reg_lambda": [1, 2, 5, 10],
                "reg_alpha": [0, 0.5, 2, 5],
                "gamma": [0, 0.5, 2, 5]
            },
        )

    return models

def cv_summary_for_best(
    estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: pd.Series,
    cv,
) -> tuple[dict[str, float], pd.DataFrame]:
    """
    Compute fold-wise CV scores for the *best estimator* and return mean/std + fold table.

    We report:
      - RMSE via neg_root_mean_squared_error (convert sign)
      - R2 via r2
    """
    scores = cross_validate(
        clone(estimator),
        X_train,
        y_train,
        groups=groups_train,
        cv=cv,
        scoring={"rmse": "neg_root_mean_squared_error", "r2": "r2"},
        n_jobs=N_JOBS,
        return_train_score=False,
        error_score="raise",
    )

    rmse_folds = -scores["test_rmse"]
    r2_folds = scores["test_r2"]

    fold_df = pd.DataFrame(
        {
            "fold": np.arange(1, len(rmse_folds) + 1),
            "cv_rmse": rmse_folds.astype(float),
            "cv_r2": r2_folds.astype(float),
        }
    )

    if not np.isfinite(rmse_folds).all() or not np.isfinite(r2_folds).all():
        raise ValueError("Non-finite CV metrics.")
    summary = {
        "cv_rmse_mean": float(rmse_folds.mean()),
        "cv_rmse_std": float(rmse_folds.std(ddof=0)),
        "cv_r2_mean": float(r2_folds.mean()),
        "cv_r2_std": float(r2_folds.std(ddof=0)),
    }
    return summary, fold_df

# =========================
# Main
# =========================
def main() -> None:
    X_train, y_train, X_int, y_int, X_ext, y_ext, groups_train, feature_cols, feature_set, mode_dir = load_xy_groups_for_mode(
        READY_DIR, TARGET, FEATURE_MODE, RUN_TAG
    )

    # Use raw training values for fold-specific imputation, including feature subsets.
    X_cal = pd.read_parquet(READY_DIR / "X_calibration.parquet")[feature_cols]
    y_cal = _load_y(READY_DIR / "y_calibration.parquet", TARGET)
    if len(X_cal) != len(y_cal) or len(X_train) != len(y_train):
        raise ValueError("Predictor/target row mismatch.")
    if not HAS_XGB:
        raise ImportError("Install xgboost to evaluate all three algorithms.")
    print("Resolved feature_set:", feature_set)
    if mode_dir is not None:
        print("Mode dir:", mode_dir)
    print("Train shape:", X_train.shape)
    print("Internal test shape:", X_int.shape)
    print("External test:", "present" if X_ext is not None else "not found")

    cv = GroupKFold(n_splits=N_SPLITS)

    rows: list[dict] = []
    cv_folds_rows: list[pd.DataFrame] = []
    models = build_models()

    requested = os.getenv("ALGORITHMS", "RF,GB,XGB").upper().split(",")
    requested = [v.strip() for v in requested]
    if not requested or set(requested) - set(models):
        raise ValueError("ALGORITHMS must contain RF, GB and/or XGB.")
    logs = PROJECT_ROOT / "logs"
    logs.mkdir(exist_ok=True)
    logging.basicConfig(filename=logs / f"{OUT_STEM}.log", level=logging.INFO,
                        format="%(asctime)s %(message)s", force=True)

    def report(message):
        print(message)
        logging.info(message)

    archive_results()
    budgets = {}
    for name, (estimator, param_dist) in models.items():
        estimator = Pipeline([("imputer", SimpleImputer(strategy="median")), ("model", estimator)])
        root, candidates = checkpoint_dir(name, estimator, param_dist, N_ITER if name in requested else None)
        if root is None:
            continue
        manifest_budget = len(candidates)
        budget_target = min(N_ITER, manifest_budget) if name in requested else manifest_budget
        complete = root / "complete.json"
        saved = json.loads(complete.read_text()) if complete.exists() else None
        valid = saved is not None and all(Path(path).is_file() and digest(Path(path)) == sha
                                         for path, sha in saved["artifacts"].items())
        if valid:
            # Legacy completion markers have no budget; infer from their saved tuning time
            # only by matching the exact cumulative trial durations and winning parameters.
            budget = saved.get("n_iter")
            if budget is None:
                elapsed = 0.0
                for i in range(1, manifest_budget + 1):
                    path = root / f"trial_{i:03d}.json"
                    if not path.exists():
                        break
                    elapsed += json.loads(path.read_text())["seconds"]
                    if np.isclose(elapsed / 60, saved["row"]["tune_minutes"], rtol=1e-10, atol=1e-12):
                        budget = i
                        break
                if budget is None:
                    raise RuntimeError(f"Cannot identify legacy completion budget: {root}")
                saved["n_iter"] = budget
                save_json(complete, saved)
            if budget > manifest_budget:
                raise RuntimeError(f"Completion exceeds manifest budget: {root}")
            if budget >= budget_target or name not in requested:
                budgets[name] = budget
                rows.append(saved["row"])
                cv_folds_rows.append(pd.DataFrame(saved["folds"]))
                report(f"{name}: completed model recovered; skipping training.")
                continue
        if name not in requested:
            if saved is not None:
                raise RuntimeError(f"Invalid completed artifacts: {root}; include {name} to repair.")
            continue
        candidates = candidates[:budget_target]
        trials = []
        for i, params in enumerate(candidates, 1):
            path = root / f"trial_{i:03d}.json"
            if path.exists():
                trial = json.loads(path.read_text())
                if trial["params"] != params or trial["trial"] != i:
                    raise RuntimeError(f"Invalid checkpoint: {path}")
                trials.append(trial)
        done = {t["trial"] for t in trials}
        report(f"{name}: {len(done)}/{len(candidates)} trials recovered.")
        for i, params in enumerate(candidates, 1):
            if i in done:
                continue
            start = time.perf_counter()
            summary, folds = cv_summary_for_best(clone(estimator).set_params(**params),
                                                 X_train, y_train, groups_train, cv)
            trial = dict(trial=i, params=params, summary=summary,
                         folds=folds.to_dict("records"), seconds=time.perf_counter()-start)
            save_json(root / f"trial_{i:03d}.json", trial)
            trials.append(trial)
            eta = np.mean([t["seconds"] for t in trials]) * (len(candidates)-len(trials))/60
            report(f"{name} {len(trials)}/{len(candidates)} | trial {i} | "
                   f"RMSE={summary['cv_rmse_mean']:.3f} | "
                   f"best={min(t['summary']['cv_rmse_mean'] for t in trials):.3f} | "
                   f"{trial['seconds']/60:.1f} min | ETA {eta:.1f} min | saved")
        best = min(trials, key=lambda t: (t["summary"]["cv_rmse_mean"], t["trial"]))
        best_params = best["params"]
        cv_summary = best["summary"]
        fold_df = pd.DataFrame(best["folds"])
        best_cv_rmse_mean = cv_summary["cv_rmse_mean"]
        tune_seconds = sum(t["seconds"] for t in trials)

        # attach identifiers to folds table
        fold_df.insert(0, "model", name)
        fold_df.insert(0, "feature_set", feature_set)
        fold_df.insert(0, "feature_mode", FEATURE_MODE)
        fold_df.insert(0, "run_tag", RUN_TAG_SAFE)
        cv_folds_rows.append(fold_df)

        print(f"Best CV RMSE (mean): {cv_summary['cv_rmse_mean']:.4f}  (std: {cv_summary['cv_rmse_std']:.4f})")
        print(f"Best CV R2   (mean): {cv_summary['cv_r2_mean']:.4f}    (std: {cv_summary['cv_r2_std']:.4f})")
        print("Best params:", best_params)

        
        # --- Retrain on full training set with optimal params (timed) ---
        t0_refit = time.perf_counter()
        unprefixed = {k.removeprefix("model__"): v for k, v in best_params.items()}
        reuse = valid and json.loads(saved["row"]["best_params"]) == unprefixed
        if reuse:
            tuned = joblib.load(saved["row"]["model_path"])
            report(f"{name}: best parameters unchanged; reusing final model.")
        else:
            tuned = clone(estimator).set_params(**best_params)
            tuned.fit(X_train, y_train)
        t1_refit = time.perf_counter()
        refit_seconds = t1_refit - t0_refit
        print(f"[TIME] {name} retrain (full train, best params): {refit_seconds/60:.2f} min ({refit_seconds:.1f} s)")

        # Calibration predictions are saved but never used for model selection.
        yhat_cal = tuned.predict(X_cal)
        cal_keys = pd.read_parquet(READY_DIR / "keys_calibration.parquet")
        if len(cal_keys) != len(y_cal):
            raise ValueError("Calibration key mismatch.")
        PREDS_DIR.mkdir(parents=True, exist_ok=True)
        atomic_write_csv(pd.concat([cal_keys.reset_index(drop=True),
            pd.DataFrame({"y_true": y_cal.to_numpy(), "y_pred": yhat_cal})], axis=1),
            PREDS_DIR / f"preds_calibration_{OUT_STEM}_{name}.csv")

        # Internal test
        yhat_int = tuned.predict(X_int)
        m_int = metrics(y_int.values, yhat_int)
        m_int_bias = metrics_with_bias(y_int.values, yhat_int)
        print(f"Internal test: R2={m_int['r2']:.3f}, RMSE={m_int['rmse']:.3f}, MAE={m_int['mae']:.3f}")

        # External test (optional)
        m_ext = {"r2": np.nan, "rmse": np.nan, "mae": np.nan}
        m_ext_bias = {"bias": np.nan, "n": 0}
        n_ext = 0
        yhat_ext = None

        if X_ext is not None and y_ext is not None:
            yhat_ext = tuned.predict(X_ext)
            m_ext = metrics(y_ext.values, yhat_ext)
            m_ext_bias = metrics_with_bias(y_ext.values, yhat_ext)
            n_ext = int(X_ext.shape[0])
            print(f"External test: R2={m_ext['r2']:.3f}, RMSE={m_ext['rmse']:.3f}, MAE={m_ext['mae']:.3f}")

        # Save model (unchanged)
        model_path = OUT_MODELS / f"{name}_{OUT_STEM}_tuned.joblib"
        tmp_model = model_path.with_suffix(".joblib.tmp")
        if not reuse:
            joblib.dump(tuned, tmp_model)
            os.replace(tmp_model, model_path)

        # -------------------------
        # NEW: optional per-model preds CSVs
        # -------------------------
        if SAVE_MODEL_PREDS:
            # internal
            df_pi = pd.DataFrame({"y_true": y_int.values, "y_pred": yhat_int})
            df_pi = maybe_attach_keys("internal", df_pi)
            atomic_write_csv(df_pi, PREDS_DIR / f"preds_internal_{OUT_STEM}_{name}.csv")

            # external (if present)
            if yhat_ext is not None and y_ext is not None:
                df_pe = pd.DataFrame({"y_true": y_ext.values, "y_pred": yhat_ext})
                df_pe = maybe_attach_keys("external", df_pe)
                atomic_write_csv(df_pe, PREDS_DIR / f"preds_external_{OUT_STEM}_{name}.csv")

        # -------------------------
        # NEW: optional 1:1 scatters for deployable models
        # -------------------------
        if MAKE_MODEL_SCATTERS:
            # internal scatter
            title_i = f"INTERNAL | {OUT_STEM} | {name} (deployable)"
            scatter_1to1(
                y_true=y_int.values,
                y_pred=yhat_int,
                title=title_i,
                out_path=PLOTS_DIR / f"scatter_1to1_internal_{OUT_STEM}_{name}.png",
                max_points=SCATTER_MAX_POINTS,
                seed=RANDOM_STATE,
            )

            # external scatter (if present)
            if yhat_ext is not None and y_ext is not None:
                title_e = f"EXTERNAL | {OUT_STEM} | {name} (deployable)"
                scatter_1to1(
                    y_true=y_ext.values,
                    y_pred=yhat_ext,
                    title=title_e,
                    out_path=PLOTS_DIR / f"scatter_1to1_external_{OUT_STEM}_{name}.png",
                    max_points=SCATTER_MAX_POINTS,
                    seed=RANDOM_STATE + 1,
                )

        # Record results (keeps existing columns; optional bias columns added safely)
        rows.append(
            {
                "run_tag": RUN_TAG_SAFE,
                "feature_mode": FEATURE_MODE,
                "feature_set": feature_set,
                "model": name,
                # old field kept for continuity (mean CV RMSE)
                "cv_rmse": best_cv_rmse_mean,
                # new: explicit mean/std
                "cv_rmse_mean": cv_summary["cv_rmse_mean"],
                "cv_rmse_std": cv_summary["cv_rmse_std"],
                "cv_r2_mean": cv_summary["cv_r2_mean"],
                "cv_r2_std": cv_summary["cv_r2_std"],
                "internal_r2": m_int["r2"],
                "internal_rmse": m_int["rmse"],
                "internal_mae": m_int["mae"],
                "external_r2": m_ext["r2"],
                "external_rmse": m_ext["rmse"],
                "external_mae": m_ext["mae"],
                "model_path": str(model_path),
                "best_params": json.dumps({k.removeprefix("model__"): v for k, v in best_params.items()}),
                "n_train": int(X_train.shape[0]),
                "n_test_internal": int(X_int.shape[0]),
                "n_test_external": n_ext,
                "n_features": int(X_train.shape[1]),
                # (optional extras; do not affect downstream)
                "internal_bias_y_minus_yhat": float(m_int_bias.get("bias", np.nan)),
                "external_bias_y_minus_yhat": float(m_ext_bias.get("bias", np.nan)),
                "tune_minutes": float(tune_seconds / 60.0),
                "retrain_minutes": saved["row"]["retrain_minutes"] if reuse else float(refit_seconds / 60.0),
            }
        )

        artifacts = [model_path, PREDS_DIR / f"preds_calibration_{OUT_STEM}_{name}.csv"]
        if SAVE_MODEL_PREDS:
            artifacts += [PREDS_DIR / f"preds_{split}_{OUT_STEM}_{name}.csv" for split in ("internal", "external")]
        if MAKE_MODEL_SCATTERS:
            artifacts += [PLOTS_DIR / f"scatter_1to1_{split}_{OUT_STEM}_{name}.png" for split in ("internal", "external")]
        budgets[name] = budget_target
        save_json(complete, dict(n_iter=budget_target, row=rows[-1], folds=fold_df.to_dict("records"),
                                 artifacts={str(p): digest(p) for p in artifacts}))
        report(f"{name}: model and outputs saved.")

    if not rows:
        raise RuntimeError("No completed models.")
    results = pd.DataFrame(rows)
    results["n_iter"] = results["model"].map(budgets)

    results = results.sort_values("cv_rmse_mean", ascending=True, kind="stable")
    selection_criterion = "min_cv_rmse"

    out_csv = OUT_RESULTS / f"{OUT_STEM}.csv"
    written_csv = atomic_write_csv(results, out_csv)

    # Write CV folds file (all models in one file)
    cv_folds = pd.concat(cv_folds_rows, ignore_index=True) if cv_folds_rows else pd.DataFrame()
    cv_folds_path = OUT_RESULTS / f"{OUT_STEM}_cv_folds.csv"
    if len(cv_folds):
        atomic_write_csv(cv_folds, cv_folds_path)

    # Meta for downstream scripts (UNCHANGED filename & keys used by train_ensemble.py)
    best_row = results.iloc[0].to_dict()
    meta = {
        "project_root": str(PROJECT_ROOT),
        "ready_dir": str(READY_DIR),
        "target": TARGET,
        "run_tag": RUN_TAG_SAFE,
        "feature_mode": FEATURE_MODE,
        "feature_set": feature_set,
        "feature_columns": feature_cols,
        "best_model": best_row["model"],
        "best_model_path": best_row["model_path"],
        "best_model_params": best_row["best_params"],
        "selection_criterion": selection_criterion,
        "cv_scheme": "GroupKFold(group) on training only",
        "groups_train_file": str(READY_DIR / "groups_train.parquet"),
        "n_train": int(best_row["n_train"]),
        "n_calibration": len(y_cal),
        "model_artifact_type": "sklearn_pipeline",
        "n_test_internal": int(best_row["n_test_internal"]),
        "n_test_external": int(best_row["n_test_external"]),
        "n_features": int(best_row["n_features"]),
        "n_splits": N_SPLITS,
        "n_iter": int(budgets[best_row["model"]]),  # compatibility: winning algorithm budget
        "n_iter_by_model": budgets,
        "random_state": RANDOM_STATE,
        "paths": {
            "results_csv": str(written_csv),
            "cv_folds_csv": (str(cv_folds_path) if len(cv_folds) else None),
            "models_dir": str(OUT_MODELS),
            # optional, harmless additions
            "model_eval_preds_dir": (str(PREDS_DIR) if SAVE_MODEL_PREDS else None),
            "model_eval_plots_dir": (str(PLOTS_DIR) if MAKE_MODEL_SCATTERS else None),
        },
    }

    meta_path = OUT_RESULTS / f"{OUT_STEM}_best_model_meta.json"
    meta["all_algorithms_complete"] = len(rows) == len(models)
    save_json(meta_path, meta)
    archive_results()

    print("\nSaved:")
    print(" -", written_csv)
    if len(cv_folds):
        print(" -", cv_folds_path)
    print(" -", meta_path)
    if SAVE_MODEL_PREDS:
        print(" - per-model preds ->", PREDS_DIR)
    if MAKE_MODEL_SCATTERS:
        print(" - per-model scatters ->", PLOTS_DIR)
    print("\nTop results:")
    print(results.head(5).to_string(index=False))

    print("TRAINING COMPLETE" if len(rows) == len(models) else "PARTIAL CONFIGURATION COMPLETE")

if __name__ == "__main__":
    main()