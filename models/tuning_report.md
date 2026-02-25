# Hyperparameter Tuning Report

| | RMSE |
|---|---|
| Before tuning | 2.5265 |
| After tuning  | 2.5205 |
| Improvement   | 0.2% |

## Best Parameters

### xgb
```
n_estimators: 406
max_depth: 3
learning_rate: 0.03987692561698912
subsample: 0.6349320440040944
colsample_bytree: 0.7989282127115555
reg_alpha: 0.08584701363017343
reg_lambda: 0.0008590287755706941
min_child_weight: 10
```
RMSE: 2.5205

### rf
```
n_estimators: 271
max_depth: 19
min_samples_split: 7
min_samples_leaf: 2
max_features: 0.7
```
RMSE: 2.8053

