# Validation Report — Mental Health AI

## 1. 5-Fold Cross-Validation

| Metric | RandomForest | XGBoost |
|--------|-------------|--------|
| MAE  | 2.3487 ± 0.0356 | 2.1903 ± 0.0426 |
| RMSE | 2.9456 ± 0.0409 | 2.7674 ± 0.0469 |
| R²   | 0.8110 ± 0.0067 | 0.8331 ± 0.0077 |

> **How to read:** Mean ± Std across 5 folds. Lower std = more stable model.

## 2. Overfitting Check (Train vs Test)

| Model | Train RMSE | Test RMSE | Ratio | Verdict |
|-------|-----------|----------|-------|---------|
| RandomForest | 1.2834 | 2.8255 | 2.202 | Overfitting ⚠️ |
| XGBoost      | 0.7235 | 2.6694 | 3.690 | Overfitting ⚠️ |

> **Rule of thumb:** Test/Train ratio < 1.25 = good. > 1.5 = overfitting.

## 3. Severity Classification Accuracy

| Model | Exact Match | Within-1-Bucket |
|-------|------------|----------------|
| RandomForest | 59.7% | — |
| XGBoost      | 63.2% | — |

> PHQ-9 score is predicted as a continuous value, then bucketed into 5 severity classes.

## 4. What Each Validation Check Means

| Check | What it detects |
|-------|-----------------|
| K-Fold CV | True generalisation — not lucky on one split |
| Train vs Test RMSE | Overfitting (memorising training data) |
| XGBoost round curve | Whether to stop boosting earlier |
| Learning curve | Whether more data would help |
| Residual plot | Systematic bias in predictions |
| Distribution plot | Regression-to-mean / range collapse |
| Severity accuracy | End-to-end bucket correctness |
