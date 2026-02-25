# Model Training Report

**Best model:** CatBoost

## Evaluation Metrics

| Model | MAE | RMSE | R² |
|-------|-----|------|----|
| RandomForest | 2.3752 | 2.9742 | 0.8065 |
| XGBoost | 2.0727 | 2.6344 | 0.8482 |
| CatBoost | 1.9925 | 2.5265 | 0.8604 |
| **Ensemble** | — | **2.6096** | — |

## Feature Engineering (25 total features)

Base: 20 original + 5 composite:

- `stress_index` — avg of burnout, job stress, financial stress
- `lifestyle_score` — sleep + exercise − alcohol
- `total_screen_load` — screen + social media + gaming hours
- `isolation_index` — (10 − social support + social media) / 2
- `work_life_ratio` — work hours / weekly sleep hours

## PHQ-9 Severity Mapping

| Range | Label |
|-------|-------|
| 0–4 | Minimal |
| 5–9 | Mild |
| 10–14 | Moderate |
| 15–19 | Moderately Severe |
| 20–27 | Severe |
