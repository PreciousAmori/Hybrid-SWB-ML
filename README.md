# Hybrid Mechanistic-Machine Learning Framework for Soil Water Depletion Prediction

## Overview

This repository provides the computational framework, prepared datasets,
modeling scripts, and reproducibility resources associated with the study:

**Hybrid mechanistic-machine learning framework for cross-site prediction
of root-zone soil water depletion in agricultural water management systems.**

The framework integrates mechanistic soil water balance (SWB) modeling
with machine learning (ML), remote sensing, meteorological observations,
soil properties, topographic characteristics, and agricultural management
information to predict daily root-zone soil water depletion (SWD).

The study investigates predictive accuracy, cross-site generalizability,
predictive uncertainty, and model interpretability in support of
agricultural water management and irrigation decision-making.

## Study Dataset

The prepared master dataset comprises:

- 45,770 daily plot-level records.
- Five agricultural research fields in Nebraska, USA.
- Ten field-year combinations spanning seven growing seasons.
- 51 predictors for pure machine learning models.
- 55 predictors for hybrid mechanistic-machine learning models.

The reference SWD is derived from a measurement-informed soil water
balance that incorporates periodic neutron probe soil water measurements
and daily water balance calculations between measurement dates.

## Modeling Configurations

| Configuration | Description |
|---|---|
| M1 | Standalone mechanistic soil water balance |
| M2 | Pure machine learning |
| M3 | Hybrid mechanistic-machine learning |

The machine learning algorithms evaluated are:

- Random Forest (RF)
- Gradient Boosting (GB)
- Extreme Gradient Boosting (XGB)

The hybrid configuration incorporates four mechanistic hydrologic
predictors:

- Current-day mechanistic SWD
- Previous-day mechanistic SWD
- Surface runoff
- Deep percolation

## Repository Structure

```text
Hybrid-SWB-ML/
|-- archive/
|   `-- exploratory/
|-- configs/
|-- data/
|   |-- raw/
|   |-- historical/
|   |-- swb_inputs/
|   |-- swb_outputs/
|   |-- TRAINING_MASTER_FINAL.csv
|   `-- TRAINING_MASTER_FINAL.parquet
|-- results/
|-- src/
|   |-- data_preparation/
|   |-- mechanistic_swb.py
|   |-- preprocessing.py
|   |-- preprocessing_LOSO.py
|   |-- train_models.py
|   |-- train_models_LOSO.py
|   |-- evaluate_mechanistic.py
|   `-- Additional analysis scripts
|-- requirements.txt
|-- requirements-manuscript.txt
`-- README.md
```

## Software Environment

The reference computational experiments were conducted using Google
Colab with Python 3.13.18.

Install the core dependencies using:

```bash
pip install -r requirements.txt
```

For manuscript table generation, install:

```bash
pip install -r requirements-manuscript.txt
```

The dependency files record the principal package versions used in
the reference environment. Successful installation of all pinned
dependencies and runtime imports has also been verified in a separate
Windows environment using Python 3.13.17 and an isolated virtual
environment.

## Reproducibility Workflow

### 1. Mechanistic Soil Water Balance

The `configs/` directory contains ten YAML configuration files
corresponding to the ten field-year combinations.

Prepared meteorological, irrigation, evapotranspiration, and available
water capacity inputs are provided in `data/swb_inputs/`.

Example execution from the repository root:

```bash
python src/mechanistic_swb.py configs/Brule_2016.yaml
```

Repeat for the remaining nine configuration files.

The generated SWB outputs are written to `data/swb_outputs/`.

All ten field-year SWB simulations have been successfully reproduced
using the repository scripts and prepared inputs. Numerical equivalence
with the reference outputs was verified for runoff, total available
water, previous-day SWD, carry-forward balance, deep percolation,
and current-day SWD.

### 2. Data Preprocessing

The primary modeling workflow uses:

```text
data/TRAINING_MASTER_FINAL.parquet
```

The preprocessing scripts construct the pure ML and hybrid ML datasets
using consistent plot-year groupings and evaluation partitions.

The principal evaluation reserves SCAL 2022 and SCAL 2023 as independent
external evaluation datasets.

The remaining development records are partitioned into approximately
70% training, 10% calibration, and 20% internal evaluation subsets
using grouped splitting.

### 3. Model Training and Hyperparameter Optimization

The training framework uses:

- Five-fold grouped cross-validation.
- Ten hyperparameter trials per algorithm and configuration.
- Random seed of 42.
- Training-fold-specific median imputation.
- Cross-validation RMSE for model selection.

The principal training scripts are:

```text
src/train_models.py
src/train_models_LOSO.py
```

Environment variables control the feature configuration, processed
data directories, experiment identifiers, and output directories.

The accompanying execution notebook provides the sequence of
experiment-specific settings and computational workflows used
in the reference experiments.

### 4. Mechanistic Baseline and Ablation Analysis

The standalone mechanistic baseline and comparisons among M1, M2,
and M3 are implemented using:

```text
src/evaluate_mechanistic.py
src/ablation_analysis.py
```

### 5. Leave-One-Site-Out Evaluation

Complementary leave-one-site-out (LOSO) evaluation examines model
transferability across the five research fields.

Each outer evaluation excludes one field from model development.
Hyperparameter optimization is performed using grouped cross-validation
within the remaining development fields.

Relevant scripts:

```text
src/preprocessing_LOSO.py
src/train_models_LOSO.py
src/loso_analysis.py
```

### 6. Additional Analyses

The repository includes scripts for:

| Analysis | Script |
|---|---|
| Domain shift | domain_shift_analysis.py |
| Residual analysis | residual_analysis.py |
| Feature selection sensitivity | feature_selection_analysis.py |
| Individual SHAP importance | explain_models_shap.py |
| Grouped SHAP importance | shap_grouped_importance.py |
| Predictive uncertainty | uncertainty_analysis.py |
| Adaptive predictive uncertainty | uncertainty_adaptive.py |
| Uncertainty visualization | plot_uncertainty_timeseries.py |

Additional scripts generate manuscript figures, tables, and
supplementary materials.

## Historical Data Preparation

The `src/data_preparation/` directory contains scripts documenting
selected stages of the historical dataset construction:

- Available water capacity extraction from spreadsheet SWB workbooks.
- Integration of revised mechanistic hydrologic predictors.
- Correction of days after planting using field-year planting dates.

These scripts require additional raw workbooks and intermediate
datasets that are not currently included.

They document individual preparation stages rather than a complete
end-to-end raw-data processing pipeline.

Execution of these historical scripts is not required for reproducing
the primary modeling experiments using the prepared datasets.

## Archived Exploratory Analyses

The `archive/exploratory/` directory preserves earlier nitrogen and
SAR missingness sensitivity experiments for methodological traceability.

These scripts are not part of the final supported modeling workflow
and retain historical configurations.

## Data Availability

The prepared master dataset and mechanistic SWB input datasets are
included in the working repository.

Original field measurement workbooks, raw satellite imagery, and
intermediate geospatial processing datasets are not currently included.

Public release of research data remains subject to applicable data
ownership, institutional, and project requirements.

## Reproducibility Status

A clean-environment functional reproducibility test was conducted on
December 6, 2026, using a fresh clone of the repository (commit
`24a2bec`) on a Windows workstation with Python 3.13.17 and an
isolated virtual environment.

### Completed Verification

- Successful installation of all pinned dependencies and runtime imports.
- Python script syntax validation.
- Execution of the mechanistic SWB workflow for all ten field-year
  configurations.
- Numerical equivalence of five mechanistic hydrologic variables
  (current-day SWD, previous-day SWD, surface runoff, deep percolation,
  and carry-forward balance) across all 45,770 modeled records.
- Successful completion of all 50 field-year-variable numerical
  equivalence checks, with a maximum absolute numerical difference
  of approximately 2.84 × 10⁻¹⁴ mm.
- Successful regeneration of both principal ML preprocessing
  configurations (pure ML and hybrid ML).
- Successful regeneration of all ten leave-one-site-out (LOSO)
  preprocessing configurations.
- Verification of partition sizes, predictor counts, shared predictor
  values, reference targets, cross-validation groups, held-out field
  exclusion, and complete dataset coverage.
- Successful reduced-budget training of Random Forest, Gradient
  Boosting, and XGBoost for both principal ML configurations using
  five-fold grouped cross-validation and one hyperparameter trial
  per algorithm.
- Generation of six trained models, 18 prediction files, and associated
  evaluation summaries and metadata.
- Preservation of the original tracked repository contents throughout
  the verification process.

### Scope and Remaining Verification

The completed tests establish clean-environment functionality of the
mechanistic SWB, data preprocessing, and principal ML training
workflows.

Full-budget ML retraining, independent LOSO model retraining, exact
numerical reproduction of the reported ML performance metrics, and
comprehensive regeneration of downstream analyses and manuscript
figures remain to be independently verified.

The reduced-budget training results are intended to verify
computational functionality rather than reproduce the optimized
predictive performance reported in the manuscript. The generated
training outputs were verified for file existence and expected counts;
prediction contents and evaluation metrics were not independently
audited during this test.

## Citation

Manuscript citation and DOI will be added when available.

## License

A software license will be added following confirmation of the
applicable ownership and distribution requirements.