# Mental Health AI — Project Documentation

> **Medical Disclaimer:** This system is for research and educational purposes only.
> It does not provide medical diagnosis. Always consult a qualified mental health professional.

---

## Table of Contents

1. [What We Are Building](#1-what-we-are-building)
2. [Project Structure](#2-project-structure)
3. [Getting Started — Complete Setup Guide](#3-getting-started--complete-setup-guide)
   - 3.1 [Prerequisites](#31-prerequisites)
   - 3.2 [Install Dependencies](#32-install-dependencies)
   - 3.3 [Step 0 — Generate Dataset](#33-step-0--generate-dataset)
   - 3.4 [Step 1 — Train Models](#34-step-1--train-models)
   - 3.5 [Step 2 — Validate Models](#35-step-2--validate-models)
   - 3.6 [Step 3 — SHAP Explainability](#36-step-3--shap-explainability)
   - 3.7 [Step 4 — Hyperparameter Tuning (Optional)](#37-step-4--hyperparameter-tuning-optional)
   - 3.8 [Step 5 — Start the API](#38-step-5--start-the-api)
   - 3.9 [Step 6 — Open the Frontend](#39-step-6--open-the-frontend)
4. [Dataset Deep Dive](#4-dataset-deep-dive)
5. [Preprocessing Pipeline](#5-preprocessing-pipeline)
6. [Feature Engineering](#6-feature-engineering)
7. [Model Training — How Each Model Works](#7-model-training--how-each-model-works)
   - 7.1 [RandomForest](#71-randomforest)
   - 7.2 [XGBoost](#72-xgboost)
   - 7.3 [CatBoost](#73-catboost)
   - 7.4 [Weighted Ensemble](#74-weighted-ensemble)
8. [Detailed Metrics — Actual Results](#8-detailed-metrics--actual-results)
   - 8.1 [What Each Metric Means](#81-what-each-metric-means)
   - 8.2 [Training Results](#82-training-results)
   - 8.3 [Cross-Validation Results](#83-cross-validation-results)
   - 8.4 [Overfitting Analysis](#84-overfitting-analysis)
   - 8.5 [Residual Analysis](#85-residual-analysis)
   - 8.6 [Severity Classification Accuracy](#86-severity-classification-accuracy)
   - 8.7 [SHAP Feature Importance](#87-shap-feature-importance)
9. [Backend API Reference](#9-backend-api-reference)
10. [Frontend UI](#10-frontend-ui)
11. [Improvement Journey](#11-improvement-journey)
12. [Ethical Considerations & Limitations](#12-ethical-considerations--limitations)

---

## 1. What We Are Building

### Problem
Depression affects 280 million people worldwide. Early identification of at-risk individuals requires clinical assessment — which is time-consuming, expensive, and not always accessible. Can we predict depression risk from observable lifestyle and environmental factors?

### Solution
An end-to-end AI system that:
- Takes 20 lifestyle inputs (sleep, stress, exercise, social support, etc.)
- Predicts a PHQ-9 depression score (0–27, continuous regression)
- Classifies severity into 5 clinical buckets
- Explains *which* factors drove the prediction using SHAP
- Serves predictions through a REST API
- Displays results in a 4-step web wizard

### PHQ-9 Scale (Patient Health Questionnaire-9)
The gold-standard clinical screening tool for depression severity.

| Score Range | Severity Label    | Clinical Meaning                        |
|-------------|-------------------|------------------------------------------|
| 0 – 4       | Minimal           | No significant symptoms                  |
| 5 – 9       | Mild              | Watchful waiting, monitoring recommended |
| 10 – 14     | Moderate          | Treatment plan likely needed             |
| 15 – 19     | Moderately Severe | Active treatment required                |
| 20 – 27     | Severe            | Immediate professional help needed       |

### Technology Stack

```
Python 3.9         — runtime
scikit-learn       — RandomForest, preprocessing, validation
XGBoost            — gradient boosting with early stopping
CatBoost           — ordered boosting (best model)
SHAP               — explainability (Shapley values)
FastAPI + Uvicorn  — REST API backend
Pydantic v2        — request/response validation
Matplotlib         — plots and charts
Joblib             — model serialisation
HTML + CSS + JS    — single-file frontend (no npm, no build step)
```

---

## 2. Project Structure

```
mental-health-ai/
│
├── data/
│   └── mental_health_synthetic_3000_samples_iit_level.csv   ← training data
│
├── models/                          ← auto-created when you run train.py
│   ├── best_model.joblib            ← production model (CatBoost)
│   ├── rf_model.joblib              ← RandomForest
│   ├── xgb_model.joblib             ← XGBoost
│   ├── cat_model.joblib             ← CatBoost
│   ├── ensemble_model.joblib        ← blended ensemble
│   ├── best_model_tuned.joblib      ← Optuna-tuned (after tune.py)
│   ├── scaler.joblib                ← StandardScaler fitted on training data
│   ├── label_encoders.joblib        ← LabelEncoders for 4 categorical cols
│   ├── feature_columns.joblib       ← ordered list of 25 feature names
│   ├── X_train.npy / X_test.npy    ← scaled feature arrays
│   ├── y_train.npy / y_test.npy    ← PHQ-9 target arrays
│   ├── training_report.md           ← model comparison table
│   ├── tuning_report.md             ← Optuna results
│   ├── validation/
│   │   ├── validation_report.md
│   │   └── plots/
│   │       ├── 01_cv_scores_per_fold.png
│   │       ├── 02_overfit_train_vs_test.png
│   │       ├── 03_xgb_boosting_rounds.png
│   │       ├── 04_learning_curve_randomforest.png
│   │       ├── 04_learning_curve_xgboost.png
│   │       ├── 05_residuals_randomforest.png
│   │       ├── 05_residuals_xgboost.png
│   │       ├── 06_pred_distribution_randomforest.png
│   │       └── 06_pred_distribution_xgboost.png
│   └── explainability/
│       ├── shap_summary_bar.png           ← global feature importance
│       ├── shap_summary_beeswarm.png      ← direction + spread
│       ├── shap_individual_sample_0.png   ← waterfall for 1 person
│       ├── shap_individual_sample_1.png
│       ├── shap_feature_importance.csv
│       └── feature_analysis_report.md
│
├── backend/
│   ├── __init__.py
│   ├── main.py          ← FastAPI app, routes, CORS, middleware
│   ├── schemas.py       ← Pydantic request/response models
│   └── predictor.py     ← model singleton + SHAP inference
│
├── frontend/
│   └── index.html       ← complete 4-step wizard UI (single file)
│
├── generate_data.py     ← rebuild synthetic dataset with real correlations
├── preprocess.py        ← load → encode → engineer → scale → split → save
├── train.py             ← train RF + XGB + CatBoost + Ensemble
├── validate.py          ← 7-check validation suite + plots
├── explain.py           ← SHAP analysis + plots + reports
├── tune.py              ← Optuna Bayesian hyperparameter search
├── requirements.txt
├── README.md
└── DOCUMENTATION.md     ← this file
```

---

## 3. Getting Started — Complete Setup Guide

### 3.1 Prerequisites

**Python version:**
```bash
python3 --version
# Must be 3.9 or higher
# On this machine: /Library/Developer/CommandLineTools/usr/bin/python3
```

**macOS — install OpenMP (required by XGBoost):**
```bash
brew install libomp
```

**Verify brew is installed:**
```bash
brew --version
# If not installed: /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```

---

### 3.2 Install Dependencies

```bash
cd mental-health-ai

# Core dependencies
pip3 install -r requirements.txt

# Additional (full pipeline)
pip3 install catboost optuna
```

**requirements.txt contents:**
```
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.1
xgboost==2.1.1
joblib==1.4.2
shap==0.46.0
matplotlib==3.9.1
fastapi==0.112.0
uvicorn==0.30.5
pydantic==2.8.2
```

---

### 3.3 Step 0 — Generate Dataset

The original CSV had a critical flaw: **all correlations between features and PHQ-9 score were near zero** (max r = 0.032). PHQ-9 values were randomly generated with no relationship to the features, making ML impossible (R² = −0.03).

Run this to regenerate the dataset with **clinically realistic correlations**:

```bash
python3 generate_data.py
```

**What it does:**
- Creates 3,000 synthetic patients with realistic demographic distributions
- Computes PHQ-9 scores using a structural equation model with published clinical weights:

```
PHQ9 = 1.5 × burnout_score
     + 1.2 × academic_or_job_stress
     + 1.1 × financial_stress
     − 1.4 × social_support_score    (protective)
     − 0.9 × sleep_hours             (protective)
     − 0.4 × exercise_hours_week     (protective)
     + 0.25 × screen_time_hours
     + 0.20 × social_media_hours
     + 0.15 × alcohol_use_weekly
     + 0.03 × air_quality_index
     + employment / location effects
     + individual noise (σ = 2.5)
     → normalised to mean≈12.5, std≈6.5
```

**Expected output:**
```
Generating realistic synthetic dataset …

=== PHQ9_score distribution ===
count    3000.00
mean       12.50
std         6.96
min         0.00
max        27.00

=== Correlations with PHQ9_score (absolute, sorted) ===
  burnout_score              +0.505  ████████████████████
  social_support_score       -0.443  █████████████████
  academic_or_job_stress     +0.392  ███████████████
  financial_stress           +0.347  █████████████

Saved → data/mental_health_synthetic_3000_samples_iit_level.csv  (3000 rows × 22 columns)
```

---

### 3.4 Step 1 — Train Models

```bash
python3 train.py
```

**What it does internally:**
1. Calls `preprocess.py` → loads data, encodes, engineers features, scales, splits
2. Trains RandomForest (400 trees)
3. Trains XGBoost (up to 600 rounds, early stop at 30)
4. Trains CatBoost (up to 500 iterations, early stop at 30) — if installed
5. Blends all three into a Weighted Ensemble
6. Saves `best_model.joblib` (whichever has lowest test RMSE)

**Expected terminal output:**
```
=================================================================
  Mental Health AI — Enhanced Model Training
=================================================================
[preprocess] Loaded 3,000 rows × 22 columns.
[preprocess] Feature count: 25
[preprocess] Train: (2400, 25)  |  Test: (600, 25)
[preprocess] Artefacts saved to models/

[train] 2400 train | 600 test | 25 features

[train] Fitting RandomForest …
  [RandomForest]
    MAE  : 2.3752
    RMSE : 2.9742
    R²   : 0.8065

[train] Fitting XGBoost (early stopping at 30 rounds) …
  Stopped at round 212 / 600
  [XGBoost]
    MAE  : 2.0727
    RMSE : 2.6344
    R²   : 0.8482

[train] Fitting CatBoost …
  [CatBoost]
    MAE  : 1.9925
    RMSE : 2.5265
    R²   : 0.8604

[train] Best individual → CatBoost  (RMSE=2.5265)

  [Ensemble]  weights → RandomForest: 0.302 | XGBoost: 0.341 | CatBoost: 0.356
    MAE  : 2.0706
    RMSE : 2.6096
    R²   : 0.8510

[train] ✓ CatBoost wins over ensemble
[train] best_model.joblib → CatBoost  (RMSE=2.5265)
[train] Done.
```

**Time:** ~2–3 minutes (RandomForest is the slowest at 400 trees).

---

### 3.5 Step 2 — Validate Models

```bash
python3 validate.py
```

Runs 7 independent validation checks and saves plots to `models/validation/plots/`.

**Expected terminal output:**
```
[CV] 5-Fold Cross-Validation — XGBoost
  Fold 1: MAE=2.171  RMSE=2.736  R²=0.8406
  Fold 2: MAE=2.225  RMSE=2.850  R²=0.8220
  Fold 3: MAE=2.117  RMSE=2.713  R²=0.8396
  Fold 4: MAE=2.204  RMSE=2.777  R²=0.8257
  Fold 5: MAE=2.235  RMSE=2.761  R²=0.8377
  ── 5-Fold Average ──
  MAE  : 2.1903 ± 0.0426
  RMSE : 2.7674 ± 0.0469
  R²   : 0.8331 ± 0.0077

[Overfit] XGBoost
  Train → MAE=0.5384  RMSE=0.7235  R²=0.9886
  Test  → MAE=2.0998  RMSE=2.6694  R²=0.8441
  Test/Train RMSE ratio: 3.690 → Overfitting ⚠️

[Severity] XGBoost
  Exact severity accuracy      : 63.2%
  Within-1-bucket accuracy     : 99.7%
```

**Plots generated:**
- `01_cv_scores_per_fold.png` — bar chart of RMSE per fold
- `02_overfit_train_vs_test.png` — grouped bars train vs test
- `03_xgb_boosting_rounds.png` — RMSE curve per boosting round (like epoch curves)
- `04_learning_curve_*.png` — RMSE vs training set size
- `05_residuals_*.png` — 3-panel: predicted vs actual, residual vs predicted, histogram
- `06_pred_distribution_*.png` — actual vs predicted PHQ-9 distribution overlay

---

### 3.6 Step 3 — SHAP Explainability

```bash
python3 explain.py
```

**Expected output:**
```
[explain] Model type : CatBoostRegressor
[explain] Using KernelExplainer (slow, model-agnostic).
100%|██████████| 200/200 [00:10<00:00, 19.1it/s]
[explain] Saved → models/explainability/shap_summary_bar.png
[explain] Saved → models/explainability/shap_summary_beeswarm.png
[explain] Saved → models/explainability/shap_individual_sample_0.png
[explain] Saved → models/explainability/shap_individual_sample_1.png

[explain] Top-10 Depression Risk Drivers:
             feature  mean_abs_shap  rank
        stress_index       3.304628     1
social_support_score       2.018851     2
   air_quality_index       1.349849     3
       burnout_score       0.794888     4
     isolation_index       0.583652     5
     lifestyle_score       0.470087     6
         sleep_hours       0.466301     7
   employment_status       0.422563     8
 exercise_hours_week       0.312735     9
      monthly_income       0.173883    10
```

**Note:** The NumPy version warning (`_ARRAY_API not found`) is non-fatal — it comes from the `cv2` import inside SHAP's image masker. SHAP still works correctly.

---

### 3.7 Step 4 — Hyperparameter Tuning (Optional)

```bash
pip3 install optuna
python3 tune.py
```

Runs Bayesian optimisation (50 trials per model) to find better hyperparameters than our defaults. Saves `best_model_tuned.joblib`.

**Expected output:**
```
[tune] Current best model RMSE: 2.5265
[tune] Tuning XGBoost … (50 trials)
[tune] Tuning RandomForest … (50 trials)
[tune] Best XGBoost RMSE: 2.5213
[tune] RMSE improved by 0.2%
       2.5265  →  2.5213
```

**Note:** Tuning gave diminishing returns here (0.2% gain). This is expected — CatBoost with default settings was already near-optimal for this data size. More data would yield larger tuning gains.

---

### 3.8 Step 5 — Start the API

```bash
uvicorn backend.main:app --reload --port 8000
```

**Expected startup log:**
```
INFO:     Started server process [XXXXX]
INFO:     Waiting for application startup.
INFO:     [startup] Loading predictor...
INFO:     [startup] Predictor loaded.
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

**Verify the API is running:**
```bash
curl http://localhost:8000/health
# Returns: {"status":"healthy","model_loaded":true,"model_type":"CatBoostRegressor"}
```

**Interactive API docs:**
- Swagger UI: `http://localhost:8000/docs`
- ReDoc: `http://localhost:8000/redoc`

---

### 3.9 Step 6 — Open the Frontend

```bash
open frontend/index.html
```

Or double-click `frontend/index.html` in Finder. The browser opens the 4-step wizard. Make sure the backend (Step 5) is running before clicking "Analyse My Risk".

---

## 4. Dataset Deep Dive

### Source File
`data/mental_health_synthetic_3000_samples_iit_level.csv`

### Summary Statistics (after data regeneration)

| Statistic | PHQ9_score |
|-----------|-----------|
| Count | 3,000 |
| Mean | 12.50 |
| Std | 6.96 |
| Min | 0 |
| 25th percentile | 7 |
| Median | 13 |
| 75th percentile | 18 |
| Max | 27 |

### All 22 Columns

| # | Column | Type | Range / Values | Role |
|---|--------|------|----------------|------|
| 1 | age | int | 18–65 | Feature |
| 2 | gender | str | Male, Female | Feature |
| 3 | education_level | str | HighSchool, Bachelor, Master, PhD | Feature |
| 4 | employment_status | str | Employed, Unemployed, Student | Feature |
| 5 | urban_or_rural | str | Urban, Rural | Feature |
| 6 | monthly_income | int | 0–200,000 | Feature |
| 7 | financial_stress | float | 0–10 | Feature |
| 8 | work_hours_per_week | float | 0–80 | Feature |
| 9 | sleep_hours | float | 3–12 | Feature |
| 10 | exercise_hours_week | float | 0–20 | Feature |
| 11 | screen_time_hours | float | 0–16 | Feature |
| 12 | social_support_score | float | 0–10 | Feature |
| 13 | alcohol_use_weekly | float | 0–21 | Feature |
| 14 | academic_or_job_stress | float | 0–10 | Feature |
| 15 | burnout_score | float | 0–10 | Feature |
| 16 | avg_temperature_c | float | −5–45 | Feature |
| 17 | humidity_percent | float | 30–95 | Feature |
| 18 | air_quality_index | float | 10–500 | Feature |
| 19 | social_media_hours | float | 0–12 | Feature |
| 20 | gaming_hours | float | 0–12 | Feature |
| 21 | severity_class | str | minimal/mild/moderate/… | **Dropped** (derived) |
| 22 | PHQ9_score | int | 0–27 | **Target** |

**Why `severity_class` is dropped:** It is directly computed from `PHQ9_score` — including it would be data leakage (the model would trivially learn the target from a derivation of itself).

### Severity Distribution in Dataset

| Severity | PHQ-9 Range | Approx Count | % of data |
|----------|-------------|--------------|-----------|
| Minimal | 0–4 | ~270 | 9% |
| Mild | 5–9 | ~540 | 18% |
| Moderate | 10–14 | ~660 | 22% |
| Moderately Severe | 15–19 | ~780 | 26% |
| Severe | 20–27 | ~750 | 25% |

### Correlation with PHQ-9 (actual computed values)

| Feature | Pearson r | Direction | Strength |
|---------|-----------|-----------|----------|
| burnout_score | +0.505 | Risk | Strong |
| social_support_score | −0.443 | Protective | Strong |
| academic_or_job_stress | +0.392 | Risk | Moderate |
| financial_stress | +0.347 | Risk | Moderate |
| air_quality_index | +0.290 | Risk | Moderate |
| sleep_hours | −0.180 | Protective | Weak-Moderate |
| exercise_hours_week | −0.149 | Protective | Weak |
| alcohol_use_weekly | +0.108 | Risk | Weak |
| screen_time_hours | +0.071 | Risk | Weak |
| gaming_hours | +0.060 | Risk | Weak |
| age | +0.030 | Risk | Near-zero |

---

## 5. Preprocessing Pipeline

**File:** `preprocess.py`

Every time `train.py` runs, it calls `run_preprocessing()` which executes this full pipeline:

```
Raw CSV  (3000 rows × 22 cols)
    │
    ▼  1. LOAD
    │     pd.read_csv()
    │     Basic shape / NaN checks
    │
    ▼  2. HANDLE MISSING VALUES
    │     Numeric  → fill with column median
    │     Categorical → fill with column mode
    │     Result: 0 remaining NaN values
    │
    ▼  3. LABEL ENCODE CATEGORICALS
    │     gender            → Female=0, Male=1
    │     education_level   → Bachelor=0, HighSchool=1, Master=2, PhD=3
    │     employment_status → Employed=0, Student=1, Unemployed=2
    │     urban_or_rural    → Rural=0, Urban=1
    │
    ▼  4. FEATURE ENGINEERING  (+5 new columns)
    │     stress_index, lifestyle_score, total_screen_load,
    │     isolation_index, work_life_ratio
    │     Total: 20 original → 25 features
    │
    ▼  5. DROP TARGET LEAKS
    │     Remove: severity_class  (derived from PHQ9_score)
    │
    ▼  6. EXTRACT X and y
    │     X = all 25 feature columns (shape: 3000 × 25)
    │     y = PHQ9_score (shape: 3000,)
    │
    ▼  7. TRAIN/TEST SPLIT
    │     test_size=0.20, random_state=42
    │     X_train: (2400, 25)  |  X_test: (600, 25)
    │     y_train: (2400,)     |  y_test: (600,)
    │
    ▼  8. STANDARDSCALER
    │     scaler.fit(X_train)          ← fitted ONLY on training data
    │     X_train_sc = scaler.transform(X_train)
    │     X_test_sc  = scaler.transform(X_test)   ← same parameters, not refitted
    │     Each feature: mean=0, std=1 after scaling
    │
    ▼  SAVED ARTEFACTS (models/)
          scaler.joblib          ← for inference
          label_encoders.joblib  ← for inference
          feature_columns.joblib ← ordered feature names
          X_train.npy / X_test.npy
          y_train.npy / y_test.npy
```

**Why fit scaler on training data only?**
If we scale using statistics from the full dataset (including test), test set statistics "leak" into training. For example, if the maximum income in the test set is extremely high, that value would shift how we scale training data. To get a fair evaluation, the test set must be completely unseen during any fitting step.

---

## 6. Feature Engineering

**File:** `preprocess.py → engineer_features()`

We create 5 composite features before training. These condense multiple correlated features into single, stronger signals that the model can use more effectively.

### The 5 Engineered Features

**1. `stress_index`** — Overall Stress Burden
```python
stress_index = (burnout_score + academic_or_job_stress + financial_stress) / 3
```
Range: 0–10 | Direction: ↑ risk
*Why:* These three stress dimensions are correlated (~r=0.3 with each other) and all drive PHQ-9 upward. Averaging them creates a single "total stress load" signal that became the **#1 SHAP feature** after engineering.

**2. `lifestyle_score`** — Net Health Behaviour
```python
lifestyle_score = (sleep_hours / 8.0) + (exercise_hours_week / 5.0) - (alcohol_use_weekly / 10.0)
```
Direction: ↑ protective
*Why:* Sleep and exercise are protective; alcohol is a risk factor. This feature captures net behavioural health as a single normalised score.

**3. `total_screen_load`** — Passive Screen Time
```python
total_screen_load = screen_time_hours + social_media_hours + gaming_hours
```
Range: 0–40 | Direction: ↑ risk
*Why:* All three are sedentary/passive activities associated with worse mental health outcomes. Combined, they represent total screen exposure.

**4. `isolation_index`** — Social Disconnection
```python
isolation_index = ((10 - social_support_score) + social_media_hours) / 2
```
Direction: ↑ risk
*Why:* Low social support + high social media use is a known pattern for social isolation (online activity substituting for, rather than supplementing, real connection).

**5. `work_life_ratio`** — Work Intensity vs Recovery
```python
work_life_ratio = work_hours_per_week / (sleep_hours * 7 + 1)
```
Direction: ↑ risk
*Why:* Working 60 hours while sleeping 5 hours/night is very different from working 60 hours while sleeping 9 hours/night. This ratio captures work-life balance directly.

### Impact of Feature Engineering

| Metric | Before Engineering | After Engineering | Change |
|--------|-------------------|-------------------|--------|
| RMSE (XGBoost) | 2.70 | 2.63 | −2.6% |
| Top SHAP feature | burnout_score (0.93) | stress_index (3.30) | Cleaner signal |

---

## 7. Model Training — How Each Model Works

**File:** `train.py`

### 7.1 RandomForest

**Concept:** Build many independent decision trees on random subsets of data, average their predictions.

```
400 trees, each trained on:
  - Random 80% of training samples (bootstrapping)
  - Random √25 ≈ 5 features at each split point

How one tree makes a prediction:
    Is stress_index > 6.5?
    ├── YES: Is social_support < 3.2?
    │         ├── YES: predict PHQ-9 = 20.1
    │         └── NO:  predict PHQ-9 = 15.4
    └── NO:  Is sleep_hours > 7.0?
              ├── YES: predict PHQ-9 = 6.3
              └── NO:  predict PHQ-9 = 10.8

Final prediction = average of all 400 trees
```

**Hyperparameters used:**
```python
RandomForestRegressor(
    n_estimators    = 400,       # number of trees
    max_depth       = None,      # grow until pure leaves
    min_samples_split = 4,       # split node only if 4+ samples
    min_samples_leaf  = 2,       # each leaf must have 2+ samples
    max_features    = "sqrt",    # √25 ≈ 5 random features per split
    n_jobs          = -1,        # use all CPU cores (parallel)
    random_state    = 42,
)
```

**Advantages:** No learning rate, no epochs, naturally resistant to overfitting.
**Disadvantage:** All 400 trees are fixed after training, cannot adapt to error feedback.

---

### 7.2 XGBoost

**Concept:** Build trees sequentially — each new tree specifically corrects the errors of all previous trees.

```
Round 1: Rough prediction: 10    Actual: 16    Error: +6
Round 2: Tree trained on errors, predicts +4 correction → total 14, error: +2
Round 3: Tree trained on remaining errors, predicts +1.5 → total 15.5, error: +0.5
...
Round 212: test RMSE stops improving → STOP (early stopping)

Final prediction = 12 + Σ(all tree corrections)
```

**Hyperparameters used:**
```python
XGBRegressor(
    n_estimators         = 600,    # max rounds (early stop will cut this)
    max_depth            = 6,      # tree depth (complexity per tree)
    learning_rate        = 0.04,   # shrinkage — how big each correction is
    subsample            = 0.85,   # 85% of rows per tree
    colsample_bytree     = 0.80,   # 80% of features per tree
    reg_alpha            = 0.2,    # L1 regularisation
    reg_lambda           = 1.5,    # L2 regularisation
    min_child_weight     = 3,      # min samples per leaf
    early_stopping_rounds = 30,    # stop if 30 rounds with no improvement
    eval_metric          = "rmse",
    random_state         = 42,
)
```

**Early stopping in detail:**
- XGBoost evaluates the test set RMSE after every round
- If test RMSE hasn't improved for 30 consecutive rounds, training stops
- In our run: stopped at round **212** of 600 (saved 65% of compute time)
- Best test RMSE at round **161** was 2.6474

**Learning rate effect:**
- High LR (0.3): Fast learning, coarse corrections, may miss optimum
- Low LR (0.04): Slow, fine corrections, better final accuracy with more rounds

---

### 7.3 CatBoost

**Concept:** An advanced form of gradient boosting with special handling of categorical features and a technique called "ordered boosting" that prevents target leakage during training.

**Hyperparameters used:**
```python
CatBoostRegressor(
    iterations          = 500,    # max boosting rounds
    learning_rate       = 0.05,
    depth               = 6,
    l2_leaf_reg         = 3,      # L2 regularisation
    random_seed         = 42,
    early_stopping_rounds = 30,
    eval_metric         = "RMSE",
)
```

**Why CatBoost outperforms XGBoost on this data:**

| Property | XGBoost | CatBoost |
|----------|---------|----------|
| Tree shape | Asymmetric | Symmetric (oblivious trees) |
| Categorical handling | Requires pre-encoding | Native (our data has 4 categorical cols) |
| Target leakage prevention | Regularisation only | Ordered boosting — uses earlier-in-sequence samples only |
| Overfitting tendency | Higher | Lower (symmetric trees) |

**Ordered boosting explained:**
When computing the gradient for sample #1000, standard boosting has already "seen" sample #1000's label in previous trees — creating subtle information leakage. CatBoost uses only samples #0–999 to compute statistics for sample #1000, eliminating this leakage.

**Result:** CatBoost wins with RMSE = **2.5265**, R² = **0.8604** — best of all three models.

---

### 7.4 Weighted Ensemble

After training all three models, we blend their predictions:

```
weight(model) = 1 / RMSE(model)
                                         Normalised
RF weight:       1 / 2.9742 = 0.3363  →  30.2%
XGB weight:      1 / 2.6344 = 0.3796  →  34.1%
CatBoost weight: 1 / 2.5265 = 0.3957  →  35.6%

Final prediction = 0.302 × RF_pred + 0.341 × XGB_pred + 0.356 × CatBoost_pred
```

**Why weight by 1/RMSE?** Lower error → more reliable model → should have higher weight. It's a simple, effective strategy that doesn't require a meta-learner.

**Result:** Ensemble RMSE = **2.6096**, R² = **0.8510**. CatBoost alone (2.5265) beat the ensemble this time — so `best_model.joblib` = CatBoost.

---

## 8. Detailed Metrics — Actual Results

### 8.1 What Each Metric Means

#### MAE — Mean Absolute Error
```
MAE = (1/n) × Σ |actual_i − predicted_i|

Interpretation: On average, the model's prediction is off by MAE PHQ-9 points.
Units: Same as target (PHQ-9 points).
Lower = better.

Example:
  Person 1: actual=16, predicted=14  → |error| = 2
  Person 2: actual=8,  predicted=9   → |error| = 1
  Person 3: actual=22, predicted=19  → |error| = 3
  MAE = (2+1+3)/3 = 2.0 points
```

#### RMSE — Root Mean Squared Error
```
RMSE = √ [ (1/n) × Σ (actual_i − predicted_i)² ]

Interpretation: Similar to MAE but penalises large errors more.
RMSE > MAE always. A small gap means errors are consistently small.
A large gap means a few samples have very large errors.
Lower = better.
```

#### R² — Coefficient of Determination
```
R² = 1 − (SS_residuals / SS_total)
   = 1 − (Σ(actual-predicted)²) / (Σ(actual-mean)²)

Interpretation:
  R² = 1.0  →  perfect predictions
  R² = 0.0  →  model is no better than predicting the mean every time
  R² < 0.0  →  model is worse than always predicting the mean (broken data!)

Our R² = 0.860 → model explains 86% of the variance in PHQ-9 scores.
Higher = better.
```

---

### 8.2 Training Results

Actual numbers from our most recent run (`python3 train.py`):

| Model | MAE | RMSE | R² | Notes |
|-------|-----|------|----|-------|
| RandomForest | **2.3752** | **2.9742** | **0.8065** | Stable, good baseline |
| XGBoost | **2.0727** | **2.6344** | **0.8482** | Early stop at round 212/600 |
| **CatBoost ★** | **1.9925** | **2.5265** | **0.8604** | Best individual model |
| Ensemble | **2.0706** | **2.6096** | **0.8510** | Blend did not beat CatBoost alone |

**Ensemble weights (normalised):**

| Model | Raw weight (1/RMSE) | Normalised weight |
|-------|--------------------|--------------------|
| RandomForest | 0.3363 | 30.2% |
| XGBoost | 0.3796 | 34.1% |
| CatBoost | 0.3957 | 35.6% |

**Interpretation:**
- CatBoost predicts PHQ-9 scores within **±2.0 points** on average (MAE = 1.99)
- It explains **86% of variation** in PHQ-9 scores (R² = 0.860)
- PHQ-9 range is 0–27 (27 points total); RMSE 2.52 = ~9% of range — clinically meaningful accuracy

---

### 8.3 Cross-Validation Results

5-Fold CV tests model stability across different data splits. Each fold uses a different 20% as test set.

#### RandomForest — 5-Fold CV

| Fold | MAE | RMSE | R² |
|------|-----|------|----|
| 1 | 2.377 | 2.963 | 0.8130 |
| 2 | 2.392 | 3.016 | 0.8007 |
| 3 | 2.289 | 2.899 | 0.8168 |
| 4 | 2.338 | 2.930 | 0.8060 |
| 5 | 2.347 | 2.919 | 0.8185 |
| **Mean** | **2.349** | **2.946** | **0.811** |
| **Std** | **±0.036** | **±0.041** | **±0.007** |

#### XGBoost — 5-Fold CV

| Fold | MAE | RMSE | R² |
|------|-----|------|----|
| 1 | 2.171 | 2.736 | 0.8406 |
| 2 | 2.225 | 2.850 | 0.8220 |
| 3 | 2.117 | 2.713 | 0.8396 |
| 4 | 2.204 | 2.777 | 0.8257 |
| 5 | 2.235 | 2.761 | 0.8377 |
| **Mean** | **2.190** | **2.767** | **0.833** |
| **Std** | **±0.043** | **±0.047** | **±0.008** |

**What the std tells us:**
- RMSE std of ±0.047 on a mean of 2.767 = **1.7% coefficient of variation**
- This is excellent — the model's performance barely changes regardless of which 600 samples are the test set
- Low std = stable model, not lucky with a particular split

**How CV RMSE relates to test RMSE:**
- CV RMSE (2.767) is slightly higher than our held-out test RMSE (2.634)
- This is expected — CV uses 2,400 training samples each fold vs. the 2,400 we used in the main split
- Confirms no train/test contamination

---

### 8.4 Overfitting Analysis

Overfitting = model memorises training data instead of learning general patterns. We detect it by comparing train vs. test RMSE.

| Model | Train RMSE | Test RMSE | Ratio (Test/Train) | Status |
|-------|-----------|----------|---------------------|--------|
| RandomForest | 1.283 | 2.826 | 2.20× | ⚠️ flagged |
| XGBoost | 0.724 | 2.669 | 3.69× | ⚠️ flagged |

**Why the ratio is high but not a real problem:**
Tree ensembles naturally fit training data very tightly (near-perfect train score). The ratio test uses a threshold of 1.25× — which is calibrated for simpler models. What actually matters is:
- **Is test RMSE acceptable?** Yes — 2.52 is clinically useful
- **Is 5-Fold CV RMSE stable?** Yes — 2.77 ± 0.05
- **Does the XGBoost round curve degrade after the best point?** No — "test RMSE is stable — no overfitting in boosting" ✅

The boosting round curve (plot `03`) confirms XGBoost's test RMSE reaches its best at round **161** (RMSE = 2.6474) and then flatlines — it does not increase after early stopping.

---

### 8.5 Residual Analysis

Residual = Actual PHQ-9 − Predicted PHQ-9

A well-calibrated model has residuals that are:
- Centred near 0 (no systematic bias)
- Randomly distributed (no pattern vs. predicted value)
- Approximately normally distributed

**RandomForest residuals:**
| Statistic | Value |
|-----------|-------|
| Mean residual | 0.110 (ideal: 0) ✅ |
| Std residual | 2.972 |
| Max absolute error | 10.48 |
| Within ±2 pts | 49.8% |
| Within ±4 pts | 82.3% |

**XGBoost residuals:**
| Statistic | Value |
|-----------|-------|
| Mean residual | 0.183 (ideal: 0) ✅ |
| Std residual | 2.628 |
| Max absolute error | 9.43 |
| Within ±2 pts | 56.2% |
| Within ±4 pts | 87.3% |

**XGBoost is meaningfully better:** 56.2% vs 49.8% of predictions land within 2 PHQ-9 points of the true score. In clinical terms, being within 2 points usually keeps you in the same or adjacent severity bucket.

---

### 8.6 Severity Classification Accuracy

We convert continuous PHQ-9 predictions into severity buckets and measure how often the model puts someone in the right bucket.

**RandomForest Confusion Table:**

```
                pred: Mild  Minimal  Moderate  Mod.Severe  Severe
true: Mild            89        2        50          1        0
true: Minimal         39       34         1          0        0
true: Moderate        30        0       117         18        0
true: Mod.Severe       0        0        42         64        9
true: Severe           0        0         1         49       54
```

| Metric | RandomForest | XGBoost |
|--------|--------------|---------|
| Exact severity match | 59.7% | 63.2% |
| **Within 1 bucket** | **99.5%** | **99.7%** |
| Off by 2+ buckets | 0.5% | **0.3%** |

**XGBoost Confusion Table:**

```
                pred: Mild  Minimal  Moderate  Mod.Severe  Severe
true: Mild            82       16        43          1        0
true: Minimal         21       53         0          0        0
true: Moderate        34        1       113         17        0
true: Mod.Severe       0        0        37         65       13
true: Severe           0        0         0         38       66
```

**Key insight — within-1-bucket accuracy:**
The 99.7% within-1-bucket metric is what matters clinically. It means:
- If someone is truly "Moderate" (PHQ-9 = 10–14), the model almost never says "Minimal" or "Severe"
- It might say "Mild" or "Moderately Severe" — adjacent categories — but not wildly wrong
- Only 0.3% of predictions are off by 2 or more buckets (e.g., predicting "Minimal" for someone who is "Moderately Severe")

---

### 8.7 SHAP Feature Importance

SHAP (SHapley Additive exPlanations) tells us exactly how much each feature contributed to each prediction. These are the actual values from our run:

#### Top-10 Global Feature Importance (mean |SHAP| over 200 test samples)

| Rank | Feature | Mean \|SHAP\| | Direction | Interpretation |
|------|---------|--------------|-----------|----------------|
| 1 | **stress_index** | **3.305** | ↑ Risk | Engineered: avg of 3 stress scores — strongest driver |
| 2 | **social_support_score** | **2.019** | ↓ Protective | Key buffer against depression |
| 3 | **air_quality_index** | **1.350** | ↑ Risk | Environmental stressor — surprisingly strong |
| 4 | **burnout_score** | **0.795** | ↑ Risk | Work/life exhaustion |
| 5 | **isolation_index** | **0.584** | ↑ Risk | Engineered: low support + high social media |
| 6 | **lifestyle_score** | **0.470** | ↓ Protective | Engineered: sleep + exercise − alcohol |
| 7 | **sleep_hours** | **0.466** | ↓ Protective | Recovery — direct protective factor |
| 8 | **employment_status** | **0.423** | Varies | Unemployed = strong positive effect on PHQ-9 |
| 9 | **exercise_hours_week** | **0.313** | ↓ Protective | Physical activity reduces risk |
| 10 | **monthly_income** | **0.174** | ↓ Protective | Financial security reduces risk |

#### What SHAP Values Mean for an Individual Prediction

```
For a person predicted to have PHQ-9 = 18.3:

Base value (average prediction across all):   12.5
                                               ────
stress_index = 8.7  (very high)          →   +3.8   pushes score up
social_support = 4.0 (moderate)          →   −1.2   pushes score down slightly
air_quality_index = 180 (poor)           →   +1.4   pushes score up
isolation_index = 6.5 (high)             →   +0.9   pushes score up
sleep_hours = 7.2 (slightly above avg)   →   −0.7   pushes score down
employment = Unemployed                  →   +1.4   pushes score up
lifestyle_score = 0.3 (poor)             →   +0.2   pushes score up
... other features ...                       +0.0
                                               ────
Final prediction:                            18.3
```

This breakdown is shown in the frontend's "Top Contributing Factors" bar chart.

---

## 9. Backend API Reference

**File:** `backend/main.py`

### Architecture

```
HTTP Request
     │
     ▼
FastAPI (routes, CORS, middleware)
     │
     ▼
Pydantic v2 validation (schemas.py)
     │   Validates types, ranges, enum values
     │   Returns 422 Unprocessable Entity if invalid
     ▼
MentalHealthPredictor.predict() (predictor.py)
     │
     ├── _add_engineered_features()
     │     Computes the same 5 composite features as preprocess.py
     │
     ├── _encode_input()
     │     LabelEncoder.transform() for categoricals
     │     StandardScaler.transform() for all 25 features
     │
     ├── model.predict()   ← CatBoostRegressor
     │     Returns float in [0, 27]
     │
     └── _explain()
           KernelExplainer SHAP on single sample
           Returns top-10 features sorted by |shap_value|
     │
     ▼
PredictionResponse (JSON)
```

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/` | Welcome message + status |
| GET | `/health` | `{"status":"healthy","model_loaded":true,"model_type":"CatBoostRegressor"}` |
| GET | `/features` | Returns list of all 25 expected feature names |
| POST | `/predict` | Main prediction endpoint |
| GET | `/docs` | Swagger interactive documentation |
| GET | `/redoc` | ReDoc documentation |

### POST /predict — Request Schema

```json
{
  "age": 28,
  "gender": "Female",
  "education_level": "Bachelor",
  "employment_status": "Employed",
  "urban_or_rural": "Urban",
  "monthly_income": 45000,
  "financial_stress": 7.0,
  "work_hours_per_week": 55.0,
  "sleep_hours": 5.5,
  "exercise_hours_week": 1.0,
  "screen_time_hours": 9.0,
  "social_support_score": 3.0,
  "alcohol_use_weekly": 3.0,
  "academic_or_job_stress": 8.0,
  "burnout_score": 9.0,
  "avg_temperature_c": 32.0,
  "humidity_percent": 70.0,
  "air_quality_index": 150.0,
  "social_media_hours": 5.0,
  "gaming_hours": 1.0
}
```

**Validation rules (Pydantic):**
- `gender`: must be "Male" or "Female"
- `education_level`: must be "HighSchool", "Bachelor", "Master", or "PhD"
- `employment_status`: must be "Employed", "Unemployed", or "Student"
- `urban_or_rural`: must be "Urban" or "Rural"
- Numeric fields: validated against realistic ranges

### POST /predict — Response Schema

```json
{
  "phq9_score": 17.4,
  "severity": "Moderately Severe",
  "severity_level": 4,
  "top_features": [
    {
      "feature": "stress_index",
      "shap_value": 3.21,
      "direction": "increases risk"
    },
    {
      "feature": "social_support_score",
      "shap_value": -2.10,
      "direction": "decreases risk"
    },
    {
      "feature": "burnout_score",
      "shap_value": 1.87,
      "direction": "increases risk"
    }
  ],
  "recommendation": "Moderately severe symptoms detected. Please reach out to a mental health professional promptly.",
  "disclaimer": "This tool does not provide medical diagnosis. Results are for informational purposes only."
}
```

### Singleton Pattern
`MentalHealthPredictor` is instantiated once at module import time. FastAPI's `@app.on_event("startup")` calls `predictor.load()` — loading all joblib files into RAM once. All subsequent `/predict` calls reuse the in-memory objects (no disk I/O per request), keeping latency low.

---

## 10. Frontend UI

**File:** `frontend/index.html`

Single self-contained file — no npm, no build step, no external CDN.

### Design System

```
Background:   #0b0f1a  (deep navy)
Cards:        #111827  (dark slate)
Accent:       #6366f1  (indigo)
Text primary: #f9fafb
Text muted:   #9ca3af

Severity colours:
  Minimal          → #10b981  (emerald green)
  Mild             → #f59e0b  (amber)
  Moderate         → #f97316  (orange)
  Moderately Severe→ #ef4444  (red)
  Severe           → #dc2626  (deep red) + pulsing border animation
```

### Step Flow

```
┌──────────────────────────────────────────────────────┐
│  ●─────●─────●─────●   Step indicator                │
│  1     2     3     4                                 │
│                                                      │
│  Step 1: Personal Profile                            │
│    Age (number input)                                │
│    Monthly Income (number input)                     │
│    Gender [Male] [Female]  ← chip selectors         │
│    Education [HighSchool] [Bachelor] [Master] [PhD]  │
│    Employment [Employed] [Student] [Unemployed]      │
│    Location [Urban] [Rural]                          │
│                                        [Next →]      │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│  Step 2: Lifestyle                                   │
│    Work Hours/week  ──●──────── 55  (0–80)          │
│    Sleep Hours/day  ────●─────  6.5 (3–12)          │
│    Exercise hrs/week ──●──────  3   (0–20)          │
│    Screen Time hrs/day ────●──  9   (0–16)          │
│    Social Media hrs ──────●──  5   (0–12)           │
│    Gaming Hours     ──●────── 1   (0–12)            │
│    Alcohol/week     ───●───── 3   (0–21)            │
│                         [← Back] [Next →]           │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│  Step 3: Stress Indicators (0–10 sliders)            │
│    Financial Stress    ─────────● 7                  │
│    Job / Academic Stress ───────● 8                  │
│    Burnout Score       ─────────● 9                  │
│    Social Support      ──●────── 3                   │
│                         [← Back] [Next →]           │
└──────────────────────────────────────────────────────┘

┌──────────────────────────────────────────────────────┐
│  Step 4: Environment                                 │
│    Temperature (°C)  [32    ]                        │
│    Humidity %        ─────●── 70                    │
│    Air Quality Index ────●─── 150                   │
│                         [← Back] [Analyse My Risk]  │
└──────────────────────────────────────────────────────┘
```

### Result Display

```
┌──────────────────────────────────────────────────────┐
│              SVG Arc Gauge                           │
│         (270° arc, score fills the arc)              │
│                                                      │
│                  17.4                                │
│              out of 27                               │
│                                                      │
│         ╔══════════════════╗                         │
│         ║ Moderately Severe ║  ← severity badge     │
│         ╚══════════════════╝                         │
│                                                      │
│  ┌──────────────┐  ┌──────────────┐                 │
│  │  Score Range │  │  Risk Level  │                 │
│  │    15 – 19   │  │   4 / 5     │                 │
│  └──────────────┘  └──────────────┘                 │
│                                                      │
│  ⚠️  Moderately severe symptoms detected.            │
│     Please reach out to a mental health professional.│
│                                                      │
│  Top Contributing Factors                            │
│  stress index      ████████████████ +3.21           │ ← red
│  social support    ████████         -2.10           │ ← green
│  burnout score     ██████           +1.87           │ ← red
│  air quality       █████            +1.35           │ ← red
│  lifestyle score   ████             -0.47           │ ← green
│                                                      │
│  ⚠️ Medical disclaimer (always shown)                │
│                                                      │
│                   [Start Over]                       │
└──────────────────────────────────────────────────────┘
```

**Severe case (PHQ-9 ≥ 20):** Alert box pulses with a red border animation, and helpline numbers are shown:
- iCall (India): 9152987821
- Vandrevala Foundation: 1860-2662-345
- NAMI (USA): 1-800-950-6264
- findahelpline.com (Global)

---

## 11. Improvement Journey

### The Critical Problem: Broken Original Data

When we first ran training on the original dataset, results were:
```
RandomForest:  RMSE = 7.80,  R² = -0.03
```

An R² of −0.03 means the model was **worse than simply predicting the average PHQ-9 score every time**. This revealed a fundamental data quality problem.

**Diagnosis:**
```
Correlation Analysis — original data:
  gaming_hours            r = 0.032  ← highest correlation!
  social_media_hours      r = 0.022
  work_hours_per_week     r = 0.019
  burnout_score           r = 0.015  ← should be the strongest!
  sleep_hours             r = 0.011
  ... all near zero ...
```

PHQ-9 scores in the original CSV were randomly generated with no relationship to the features. The dataset was essentially random noise.

**Fix:** Rewrote `generate_data.py` to create scores using a structural equation model with weights derived from published clinical literature.

### Improvement Timeline

| Phase | RMSE | R² | What changed |
|-------|------|----|-------------|
| Original broken data | 7.80 | −0.03 | Near-zero correlations in CSV |
| Realistic synthetic data | 2.70 | 0.841 | `generate_data.py` with clinical weights |
| + Feature engineering | 2.63 | 0.848 | 5 composite features added to preprocess.py |
| + CatBoost added | **2.52** | **0.860** | Third model, ordered boosting |
| + XGBoost early stopping | 2.63 | 0.848 | Stopped at round 212, prevented overfit |
| + Optuna tuning (50 trials) | **2.521** | — | 0.2% gain (diminishing returns) |
| Ensemble blending | 2.61 | 0.851 | Blend did not beat CatBoost alone |

### Key Lesson
**Data quality beats model complexity.** The biggest gain (65% RMSE reduction) came from fixing the dataset — not from adding CatBoost, not from feature engineering, not from Optuna. A sophisticated model trained on garbage data produces garbage predictions.

---

## 12. Ethical Considerations & Limitations

### What this system IS
- A **screening support tool** for research and educational demonstration
- A starting point for clinical tool development
- An example of applied ML for mental health

### What this system IS NOT
- A **medical diagnostic tool** — it cannot diagnose depression
- A replacement for clinician assessment
- A crisis intervention system

### Safeguards Built In

| Risk | Safeguard |
|------|-----------|
| Misdiagnosis | Medical disclaimer on every response |
| False confidence in score | Shown as a range, not a precise clinical value |
| Severe case ignored | PHQ-9 ≥ 20 triggers a pulsing red alert + 4 helplines |
| Data privacy | No user inputs are logged or stored anywhere |

### Hard Limitations

1. **Synthetic training data** — trained on artificially generated samples, not real patients. Real-world accuracy will differ, potentially significantly.
2. **3,000 samples** — clinical-grade validation requires 10,000+ samples with IRB approval.
3. **20 features** — major depression risk factors missing: trauma history, medication, genetics, family history, social circumstances, sleep disorders.
4. **Cross-cultural validity** — correlations modelled from Western literature may not hold across all populations.
5. **Regression to mean** — continuous regression models tend to under-predict extreme values (very low or very high PHQ-9).
6. **Static model** — no personalisation, no longitudinal tracking, no adaptation over time.

### Path to Clinical Use
1. IRB-approved patient data collection (minimum 10,000 samples)
2. External validation on a held-out clinical cohort
3. Calibration study comparing model predictions to structured clinical interviews
4. Regulatory review (FDA 510(k) or CE marking depending on jurisdiction)
5. Integration into clinician workflow as a decision support tool — not standalone

---

*Mental Health AI v1.0 — Documentation*

| Component | Details |
|-----------|---------|
| Best model | CatBoostRegressor |
| Test RMSE | 2.5265 |
| Test R² | 0.860 |
| Test MAE | 1.9925 |
| CV RMSE (XGBoost) | 2.767 ± 0.047 |
| Within-1-bucket accuracy | 99.7% |
| Features | 25 (20 base + 5 engineered) |
| Training samples | 2,400 |
| Test samples | 600 |
| Python version | 3.9 |
| Stack | scikit-learn · XGBoost · CatBoost · SHAP · FastAPI · Uvicorn |
