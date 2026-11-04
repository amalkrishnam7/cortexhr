from pathlib import Path
from datetime import datetime
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.calibration import calibration_curve

from xgboost import XGBClassifier


warnings.filterwarnings("ignore", category=UserWarning)

# --------------------------------------------------
# 1. PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "03_Data" / "csv" / "attrition_dataset.csv"
BENCHMARK_PATH = ROOT / "03_Data" / "csv" / "baseline_benchmarks.csv"

REPORT_DIR = ROOT / "reports" / "day13"
MODEL_DIR = ROOT / "models" / "attrition-v2"

REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

TARGET = "left_within_12m"
MODEL_VERSION = "attrition-v2"
RANDOM_STATE = 42

# Use the same five-fold CV configuration as Task 3.
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=RANDOM_STATE,
)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

print("\nLoading attrition dataset...")

df = pd.read_csv(DATA_PATH)

if TARGET not in df.columns:
    raise ValueError(f"Target column '{TARGET}' was not found.")

print("Dataset shape:", df.shape)

X = df.drop(
    columns=[
        "left_within_12m",
        "exit_date",
        "resignation_date",
        "exit_reason",
        "exit_interview_done",
        "fnf_settlement_amount",
        "voluntary_left_within_12m",
        "row_id",
        "employee_id",
        "observation_date",
        "source",
    ],
    errors="ignore",
).copy()

y = df[TARGET].astype(int)

if y.nunique() != 2:
    raise ValueError("The target must contain exactly two classes.")

print("Features:", X.shape[1])
print("Employees:", X.shape[0])
print("Attrition cases:", int(y.sum()))
print("Attrition rate:", round(y.mean(), 4))

# --------------------------------------------------
# 3. PREPROCESSING
# --------------------------------------------------

numeric_cols = X.select_dtypes(include="number").columns.tolist()
categorical_cols = X.select_dtypes(exclude="number").columns.tolist()

numeric_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ]
)

categorical_pipeline = Pipeline(
    steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ]
)

preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", numeric_pipeline, numeric_cols),
        ("categorical", categorical_pipeline, categorical_cols),
    ]
)

# --------------------------------------------------
# 4. METRIC FUNCTIONS
# --------------------------------------------------

def calculate_metrics(y_true, probabilities):
    predictions = (probabilities >= 0.50).astype(int)

    return {
        "roc_auc": roc_auc_score(y_true, probabilities),
        "pr_auc": average_precision_score(y_true, probabilities),
        "precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "f1": f1_score(
            y_true, predictions, zero_division=0
        ),
        "accuracy": accuracy_score(y_true, predictions),
    }


def calculate_fold_metrics(y_true, probabilities):
    fold_results = []

    for train_idx, valid_idx in cv.split(X, y):
        fold_result = calculate_metrics(
            y.iloc[valid_idx],
            probabilities[valid_idx],
        )
        fold_results.append(fold_result)

    return pd.DataFrame(fold_results)


def summarize_model(model_name, fold_results):
    summary = {"model": model_name}

    for metric in fold_results.columns:
        summary[f"{metric}_mean"] = fold_results[metric].mean()
        summary[f"{metric}_sd"] = fold_results[metric].std(ddof=1)

    return summary


# --------------------------------------------------
# 5. LOGISTIC REGRESSION BASELINE
# --------------------------------------------------

print("\nEvaluating Logistic Regression baseline...")

baseline_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        (
            "model",
            LogisticRegression(
                class_weight="balanced",
                max_iter=2000,
                random_state=RANDOM_STATE,
            ),
        ),
    ]
)

baseline_oof = cross_val_predict(
    baseline_pipeline,
    X,
    y,
    cv=cv,
    method="predict_proba",
    n_jobs=1,
)[:, 1]

baseline_fold_metrics = calculate_fold_metrics(y, baseline_oof)

baseline_summary = summarize_model(
    "Logistic Regression (same folds)",
    baseline_fold_metrics,
)

print("Baseline CV ROC-AUC:",
      round(baseline_summary["roc_auc_mean"], 4))
print("Baseline CV PR-AUC:",
      round(baseline_summary["pr_auc_mean"], 4))


# --------------------------------------------------
# 6. XGBOOST HYPERPARAMETER TUNING
# --------------------------------------------------

print("\nStarting XGBoost tuning...")

# Four small configurations to keep the experiment manageable.
parameter_trials = [
    {
        "n_estimators": 150,
        "max_depth": 2,
        "learning_rate": 0.05,
        "min_child_weight": 1,
    },
    {
        "n_estimators": 200,
        "max_depth": 3,
        "learning_rate": 0.05,
        "min_child_weight": 1,
    },
    {
        "n_estimators": 250,
        "max_depth": 2,
        "learning_rate": 0.03,
        "min_child_weight": 3,
    },
    {
        "n_estimators": 200,
        "max_depth": 3,
        "learning_rate": 0.03,
        "min_child_weight": 3,
    },
]

tuning_results = []
trial_predictions = {}

for trial_number, params in enumerate(parameter_trials, start=1):

    print(f"\nTrial {trial_number}/{len(parameter_trials)}")
    print("Parameters:", params)

    xgb_model = XGBClassifier(
        **params,
        objective="binary:logistic",
        eval_metric="logloss",
        tree_method="hist",
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=1.0,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )

    xgb_pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", xgb_model),
        ]
    )

    oof_probabilities = cross_val_predict(
        xgb_pipeline,
        X,
        y,
        cv=cv,
        method="predict_proba",
        n_jobs=1,
    )[:, 1]

    fold_results = calculate_fold_metrics(y, oof_probabilities)

    trial_summary = summarize_model(
        f"XGBoost Trial {trial_number}",
        fold_results,
    )

    trial_summary.update(params)
    tuning_results.append(trial_summary)

    trial_predictions[trial_number] = oof_probabilities

    print(
        "Mean CV PR-AUC:",
        round(trial_summary["pr_auc_mean"], 4),
    )
    print(
        "Mean CV ROC-AUC:",
        round(trial_summary["roc_auc_mean"], 4),
    )

# Save tuning log.
tuning_df = pd.DataFrame(tuning_results)
tuning_df.to_csv(REPORT_DIR / "tuning_log.csv", index=False)

# Select the configuration with the highest mean fold PR-AUC.
best_trial_index = tuning_df["pr_auc_mean"].idxmax()
best_trial = tuning_df.loc[best_trial_index]

best_trial_number = int(best_trial_index) + 1
best_params = parameter_trials[best_trial_number - 1]

best_oof = trial_predictions[best_trial_number]

print("\nBest XGBoost trial:", best_trial_number)
print("Best parameters:", best_params)
print("Best mean CV PR-AUC:", round(best_trial["pr_auc_mean"], 4))


# --------------------------------------------------
# 7. EVALUATE BEST XGBOOST MODEL
# --------------------------------------------------

best_fold_metrics = calculate_fold_metrics(y, best_oof)

xgb_summary = summarize_model(
    "XGBoost v2 (same folds)",
    best_fold_metrics,
)

fold_metrics_df = pd.concat(
    [
        baseline_fold_metrics.assign(
            model="Logistic Regression"
        ),
        best_fold_metrics.assign(
            model="XGBoost v2"
        ),
    ],
    ignore_index=True,
)

fold_metrics_df.insert(
    0,
    "fold",
    list(range(1, 6)) + list(range(1, 6)),
)

fold_metrics_df.to_csv(
    REPORT_DIR / "fold_metrics.csv",
    index=False,
)


# --------------------------------------------------
# 8. COMPARISON WITH BASELINE BENCHMARKS
# --------------------------------------------------

print("\nPreparing model comparison...")

comparison_rows = []

# Include the supplied benchmark models, excluding the known leaky model.
if BENCHMARK_PATH.exists():

    benchmark_df = pd.read_csv(BENCHMARK_PATH)

    benchmark_df = benchmark_df[
        ~benchmark_df["model"].str.contains(
            "LEAKY", case=False, na=False
        )
    ].copy()

    benchmark_df["evaluation_source"] = (
        "Supplied baseline benchmark"
    )

    comparison_rows.append(benchmark_df)

# Add the original baseline evaluated again on the same folds.
comparison_rows.append(
    pd.DataFrame(
        [
            {
                **baseline_summary,
                "evaluation_source": "Task 13 same-fold CV",
            },
            {
                **xgb_summary,
                "evaluation_source": "Task 13 same-fold CV",
            },
        ]
    )
)

comparison_df = pd.concat(
    comparison_rows,
    ignore_index=True,
    sort=False,
)

comparison_df.to_csv(
    REPORT_DIR / "baseline_comparison.csv",
    index=False,
)

print("\nModel comparison:")
print(
    comparison_df[
        [
            "model",
            "roc_auc_mean",
            "pr_auc_mean",
            "precision_mean",
            "recall_mean",
            "f1_mean",
            "accuracy_mean",
        ]
    ].to_string(index=False)
)


# --------------------------------------------------
# 9. CALIBRATION CHECK
# --------------------------------------------------

print("\nChecking probability calibration...")

calibration_rows = []

for model_name, probabilities in [
    ("Logistic Regression", baseline_oof),
    ("XGBoost v2", best_oof),
]:

    calibration_rows.append(
        {
            "model": model_name,
            "brier_score": brier_score_loss(y, probabilities),
            "log_loss": log_loss(
                y,
                probabilities,
                labels=[0, 1],
            ),
        }
    )

calibration_df = pd.DataFrame(calibration_rows)

calibration_df.to_csv(
    REPORT_DIR / "calibration_metrics.csv",
    index=False,
)

print(calibration_df.to_string(index=False))

# Plot calibration curves.
plt.figure(figsize=(8, 6))

for model_name, probabilities in [
    ("Logistic Regression", baseline_oof),
    ("XGBoost v2", best_oof),
]:

    fraction_positive, mean_predicted = calibration_curve(
        y,
        probabilities,
        n_bins=10,
        strategy="quantile",
    )

    plt.plot(
        mean_predicted,
        fraction_positive,
        marker="o",
        label=model_name,
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Perfect calibration",
)

plt.xlabel("Mean predicted probability")
plt.ylabel("Observed attrition rate")
plt.title("Day 13: Model Calibration Comparison")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "calibration_comparison.png",
    dpi=150,
)

plt.close()


# --------------------------------------------------
# 10. SAVE OUT-OF-FOLD PREDICTIONS
# --------------------------------------------------

oof_df = pd.DataFrame(
    {
        "actual_attrition": y.to_numpy(),
        "logistic_regression_probability": baseline_oof,
        "xgboost_v2_probability": best_oof,
    }
)

oof_df.to_csv(
    REPORT_DIR / "oof_predictions.csv",
    index=False,
)


# --------------------------------------------------
# 11. TRAIN FINAL MODEL ON FULL DATASET
# --------------------------------------------------

print("\nTraining final XGBoost v2 model on full dataset...")

final_xgb = XGBClassifier(
    **best_params,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    random_state=RANDOM_STATE,
    n_jobs=1,
)

final_pipeline = Pipeline(
    steps=[
        ("preprocessor", preprocessor),
        ("model", final_xgb),
    ]
)

final_pipeline.fit(X, y)

model_path = MODEL_DIR / "attrition_v2_pipeline.joblib"

joblib.dump(final_pipeline, model_path)


# --------------------------------------------------
# 12. SAVE MODEL METADATA
# --------------------------------------------------

metadata = {
    "model_version": MODEL_VERSION,
    "created_at": datetime.now().isoformat(timespec="seconds"),
    "target": TARGET,
    "dataset": str(DATA_PATH.relative_to(ROOT)),
    "dataset_rows": int(len(df)),
    "feature_count": int(X.shape[1]),
    "numeric_features": numeric_cols,
    "categorical_features": categorical_cols,
    "excluded_columns": [
        "left_within_12m",
        "exit_date",
        "resignation_date",
        "exit_reason",
        "exit_interview_done",
        "fnf_settlement_amount",
        "voluntary_left_within_12m",
        "row_id",
        "employee_id",
        "observation_date",
        "source",
    ],
    "cross_validation": {
        "type": "StratifiedKFold",
        "n_splits": 5,
        "shuffle": True,
        "random_state": RANDOM_STATE,
    },
    "selection_metric": "Mean fold PR-AUC",
    "best_trial": best_trial_number,
    "best_parameters": best_params,
    "oof_metrics": {
        "roc_auc_mean": float(xgb_summary["roc_auc_mean"]),
        "roc_auc_sd": float(xgb_summary["roc_auc_sd"]),
        "pr_auc_mean": float(xgb_summary["pr_auc_mean"]),
        "pr_auc_sd": float(xgb_summary["pr_auc_sd"]),
        "precision_mean": float(xgb_summary["precision_mean"]),
        "recall_mean": float(xgb_summary["recall_mean"]),
        "f1_mean": float(xgb_summary["f1_mean"]),
        "accuracy_mean": float(xgb_summary["accuracy_mean"]),
    },
    "calibration": (
        calibration_df[
            calibration_df["model"] == "XGBoost v2"
        ].iloc[0].to_dict()
    ),
    "calibration_status": (
        "Evaluated using out-of-fold predictions; "
        "no calibration adjustment applied yet."
    ),
}

metadata_path = MODEL_DIR / "metadata.json"

with open(metadata_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)


# --------------------------------------------------
# 13. SAVE DAY 13 REPORT
# --------------------------------------------------

report = f"""
# Day 13 - Attrition Model v2

## Dataset
- Rows: {len(df)}
- Features used: {X.shape[1]}
- Attrition cases: {int(y.sum())}
- Attrition rate: {y.mean():.4f}

## Leakage prevention
The target and exit-related information were excluded from model features.
The same five-fold StratifiedKFold configuration from Task 3 was reused:
shuffle=True, random_state=42.

## Model selection
- Model: XGBoost
- Selected trial: {best_trial_number}
- Selection metric: Mean fold PR-AUC
- Parameters: {best_params}

## Same-fold comparison

### Logistic Regression
- ROC-AUC: {baseline_summary['roc_auc_mean']:.4f}
- PR-AUC: {baseline_summary['pr_auc_mean']:.4f}

### XGBoost v2
- ROC-AUC: {xgb_summary['roc_auc_mean']:.4f}
- PR-AUC: {xgb_summary['pr_auc_mean']:.4f}
- Precision at 0.50: {xgb_summary['precision_mean']:.4f}
- Recall at 0.50: {xgb_summary['recall_mean']:.4f}
- F1 at 0.50: {xgb_summary['f1_mean']:.4f}

## Calibration
Calibration metrics and the calibration plot are saved separately.
No calibration adjustment has been applied yet. Review the Brier score,
log loss, and calibration curve before deciding whether calibration is needed.

## Model artifact
{model_path.relative_to(ROOT)}

## Important limitation
The model is a decision-support tool for human HR review. It must not be
used as the sole basis for employment decisions or adverse action.
"""

report_path = REPORT_DIR / "day13_model_report.md"

report_path.write_text(
    report.strip(),
    encoding="utf-8",
)

print("\n========================================")
print("DAY 13 MODEL TRAINING COMPLETED")
print("========================================")
print("Model saved:", model_path)
print("Metadata saved:", metadata_path)
print("Comparison saved:", REPORT_DIR / "baseline_comparison.csv")
print("Tuning log saved:", REPORT_DIR / "tuning_log.csv")
print("Calibration metrics:", REPORT_DIR / "calibration_metrics.csv")
print("Calibration chart:", REPORT_DIR / "calibration_comparison.png")
print("OOF predictions:", REPORT_DIR / "oof_predictions.csv")
print("Fold metrics:", REPORT_DIR / "fold_metrics.csv")
print("Report saved:", report_path)