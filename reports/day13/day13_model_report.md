# Day 13 - Attrition Model v2

## Dataset
- Rows: 2389
- Features used: 31
- Attrition cases: 349
- Attrition rate: 0.1461

## Leakage prevention
The target and exit-related information were excluded from model features.
The same five-fold StratifiedKFold configuration from Task 3 was reused:
shuffle=True, random_state=42.

## Model selection
- Model: XGBoost
- Selected trial: 3
- Selection metric: Mean fold PR-AUC
- Parameters: {'n_estimators': 250, 'max_depth': 2, 'learning_rate': 0.03, 'min_child_weight': 3}

## Same-fold comparison

### Logistic Regression
- ROC-AUC: 0.6994
- PR-AUC: 0.3099

### XGBoost v2
- ROC-AUC: 0.7304
- PR-AUC: 0.3684
- Precision at 0.50: 0.7400
- Recall at 0.50: 0.0488
- F1 at 0.50: 0.0912

## Calibration
Calibration metrics and the calibration plot are saved separately.
No calibration adjustment has been applied yet. Review the Brier score,
log loss, and calibration curve before deciding whether calibration is needed.

## Model artifact
models\attrition-v2\attrition_v2_pipeline.joblib
