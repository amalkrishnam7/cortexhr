
from pathlib import Path
import sys
import json

import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_PATH = ROOT / "03_Data" / "csv" / "attrition_scoring_2026.csv"
SAMPLE_PATH = ROOT / "03_Data" / "csv" / "sample_attrition_risk.csv"

MODEL_PATH = ROOT / "models" / "attrition-v2" / "attrition_v2_pipeline.joblib"

REPORT_DIR = ROOT / "reports" / "day14"
REPORT_DIR.mkdir(parents=True, exist_ok=True)

MODEL_VERSION = "attrition-v2"

# Import the original risk-band function.
sys.path.insert(0, str(ROOT / "05_Starter"))
from cortexhr_helpers import risk_bands


# --------------------------------------------------
# 2. LOAD DATA AND MODEL
# --------------------------------------------------

print("Loading scoring dataset and model...")

df = pd.read_csv(DATA_PATH)
sample = pd.read_csv(SAMPLE_PATH)

pipeline = joblib.load(MODEL_PATH)

preprocessor = pipeline.named_steps["preprocessor"]
model = pipeline.named_steps["model"]

feature_names = list(preprocessor.feature_names_in_)

X = df[feature_names].copy()

print("Employees:", len(df))
print("Model features:", len(feature_names))


# --------------------------------------------------
# 3. SCORE ALL EMPLOYEES
# --------------------------------------------------

print("\nScoring employees...")

probabilities = pipeline.predict_proba(X)[:, 1]

bands = risk_bands(probabilities)

print("Scoring completed.")
print("Risk band counts:")
print(pd.Series(bands).value_counts())


# --------------------------------------------------
# 4. TRANSFORM FEATURES FOR SHAP
# --------------------------------------------------

print("\nPreparing SHAP explanations...")

X_transformed = preprocessor.transform(X)

transformed_names = preprocessor.get_feature_names_out()

# Convert sparse matrix to dense if necessary.
if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

X_transformed = np.asarray(X_transformed)

print("Transformed feature shape:", X_transformed.shape)


# --------------------------------------------------
# 5. CALCULATE SHAP VALUES
# --------------------------------------------------

print("\nCalculating SHAP values...")

explainer = shap.TreeExplainer(model)

shap_explanation = explainer(X_transformed)

shap_values = np.asarray(shap_explanation.values)

# For binary classification, use the positive-class output.
if shap_values.ndim == 3:
    shap_values = shap_values[:, :, 1]

print("SHAP shape:", shap_values.shape)


# --------------------------------------------------
# 6. MAP TRANSFORMED FEATURES TO ORIGINAL FEATURES
# --------------------------------------------------

# The transformed columns include one-hot encoded categories.
# Combine their absolute contributions under the original
# feature name for understandable employee-level explanations.

original_feature_names = []

for name in transformed_names:
    clean_name = name.split("__", 1)[-1]

    if clean_name in feature_names:
        original_feature_names.append(clean_name)
    else:
        matches = [
            feature for feature in feature_names
            if clean_name.startswith(feature + "_")
        ]

        if matches:
            original_feature_names.append(
                max(matches, key=len)
            )
        else:
            original_feature_names.append(clean_name)

unique_features = list(dict.fromkeys(original_feature_names))

aggregated_shap = np.zeros(
    (len(df), len(unique_features))
)

for index, feature in enumerate(original_feature_names):
    target_index = unique_features.index(feature)

    aggregated_shap[:, target_index] += shap_values[:, index]

print("Original explanation features:", len(unique_features))


# --------------------------------------------------
# 7. HUMAN-READABLE REASON LOOKUP
# --------------------------------------------------


def describe_feature(feature, value, contribution):
    """
    Explain how a feature contributed to the model score.
    SHAP direction describes model behaviour, not causation.
    """

    direction = (
        "higher"
        if contribution > 0
        else "lower"
    )

    explanations = {
        "tenure_months":
            f"Length of service: {value:.0f} months",

        "total_experience_years":
            f"Total work experience: {value:.1f} years",

        "previous_employers_count":
            f"Previous employers recorded: {value:.0f}",

        "commute_distance_km":
            f"Recorded commuting distance: {value:.1f} km",

        "annual_fixed_pay":
            "Recorded annual fixed pay",

        "comp_ratio":
            f"Pay relative to role midpoint: {value:.2f}x",

        "raises_received":
            f"Recorded salary increases: {value:.0f}",

        "last_raise_pct":
            f"Most recent recorded pay increase: {value:.1f}%",

        "months_since_last_raise":
            f"Months since last recorded pay increase: {value:.0f}",

        "promotions_received":
            f"Recorded promotions: {value:.0f}",

        "months_since_last_promotion":
            f"Months since last recorded promotion: {value:.0f}",

        "internal_transfers":
            f"Recorded internal transfers: {value:.0f}",

        "last_performance_rating":
            f"Recorded performance rating: {value:.1f}",

        "last_engagement_score":
            f"Recorded engagement score: {value:.1f}/5",

        "manager_changes_12m":
            f"Manager changes in the last 12 months: {value:.0f}",

        "training_hours_12m":
            f"Recorded training hours in the last 12 months: {value:.1f}",

        "attendance_rate_3m":
            f"Recorded attendance rate: {value:.1%}",

        "late_arrivals_3m":
            f"Recorded late arrivals in the last three months: {value:.0f}",

        "avg_overtime_hours_per_month_3m":
            f"Average monthly overtime: {value:.1f} hours",

        "avg_hours_worked_3m":
            f"Average working hours: {value:.1f} per day",

        "wfh_share_3m":
            f"Recorded work-from-home share: {value:.1%}",

        "unpaid_leave_days_6m":
            f"Recorded unpaid leave in the last six months: {value:.1f} days",

        "paid_leave_days_6m":
            f"Recorded paid leave in the last six months: {value:.0f} days",

        "dept_attrition_rate_prior_12m":
            "Historical department attrition rate"
    }

    description = explanations.get(
        feature,
        f"Recorded {feature.replace('_', ' ')}"
    )

    return (
        f"{description}. "
        f"This feature contributed to a {direction} model score."
    )


# --------------------------------------------------
# 8. SELECT TOP THREE DRIVERS PER EMPLOYEE
# --------------------------------------------------

print("\nGenerating individual explanations...")

# Exclude potentially sensitive or proxy features
# from employee-facing explanations.
EXPLANATION_EXCLUDED_FEATURES = {
    "highest_education",
    "department_id",
    "role_id",
    "job_level",
    "work_location",
    "work_mode",
    "employment_type",
}

reasons = []

for row_index in range(len(df)):

    # Select the three largest absolute SHAP contributions.
    # Keep only eligible features for individual explanations.
    eligible_indices = [
        i for i, feature in enumerate(unique_features)
        if feature not in EXPLANATION_EXCLUDED_FEATURES
    ]

    # Select the three strongest eligible SHAP contributions.
    top_indices = sorted(
        eligible_indices,
        key=lambda i: abs(aggregated_shap[row_index, i]),
        reverse=True
    )[:3]


    employee_reasons = []

    for feature_index in top_indices:

        feature = unique_features[feature_index]
        contribution = aggregated_shap[row_index, feature_index]

        value = df.iloc[row_index][feature]

        if pd.isna(value):
            description = (
                f"No recorded value for "
                f"{feature.replace('_', ' ')} influenced the estimate"
            )

        elif isinstance(value, (int, float, np.integer, np.floating)):
            description = describe_feature(
                feature,
                float(value),
                contribution,
            )

        else:
            description = (
                f"Recorded {feature.replace('_', ' ')} "
                f"({value}) influenced the model's estimate"
            )

        employee_reasons.append(description)

    reasons.append(employee_reasons)


# --------------------------------------------------
# 9. BUILD FINAL OUTPUT
# --------------------------------------------------

print("\nBuilding final report...")

output = pd.DataFrame({
    "prediction_id": [
        f"AR-{i:04d}"
        for i in range(1, len(df) + 1)
    ],

    "employee_id": df["employee_id"],
    "department_id": df["department_id"],
    "as_of_date": df["observation_date"],
    "risk_score_12m": probabilities,
    "risk_band": bands,

    "top_reason_1": [r[0] for r in reasons],
    "top_reason_2": [r[1] for r in reasons],
    "top_reason_3": [r[2] for r in reasons],

    "model_version": MODEL_VERSION,

    "model_note": (
        "Model-generated support signal only. "
        "Requires human review; not a decision or "
        "a determination of an employee's intention."
    ),
})

# Match the sample's exact columns and order.
output = output[sample.columns.tolist()]

output.to_csv(
    REPORT_DIR / "attrition_risk_explanations.csv",
    index=False,
)

# Save 10 sample rows for human review.
output.head(10).to_csv(
    REPORT_DIR / "sample_10_rows.csv",
    index=False,
)


# --------------------------------------------------
# 10. SAVE SHAP DRIVER DETAILS
# --------------------------------------------------

global_importance = pd.DataFrame({
    "feature": unique_features,
    "mean_absolute_shap": np.mean(
        np.abs(aggregated_shap),
        axis=0,
    ),
})

global_importance = global_importance.sort_values(
    "mean_absolute_shap",
    ascending=False,
)

global_importance.to_csv(
    REPORT_DIR / "shap_top_drivers.csv",
    index=False,
)

# SHAP summary chart using original feature names.
plt.figure(figsize=(10, 8))

top_features = global_importance.head(15)["feature"].tolist()

top_indices = [
    unique_features.index(feature)
    for feature in top_features
]

shap.summary_plot(
    aggregated_shap[:, top_indices],
    features=df[top_features],
    feature_names=top_features,
    show=False,
)

plt.title("Day 14: SHAP Summary - Attrition Model v2")
plt.tight_layout()

plt.savefig(
    REPORT_DIR / "shap_summary.png",
    dpi=150,
    bbox_inches="tight",
)

plt.close()


# --------------------------------------------------
# 11. SAVE WORDING REVIEW
# --------------------------------------------------

wording_review = pd.DataFrame({
    "feature": [
        "tenure_months",
        "last_engagement_score",
        "commute_distance_km",
    ],
    "review_question": [
        "Does the wording unfairly suggest that new joiners are a problem?",
        "Does the wording imply that an employee is personally at fault?",
        "Does the wording avoid assuming that the employee can change their commute?",
    ],
    "review_status": ["Needs human review"] * 3,
})

wording_review.to_csv(
    REPORT_DIR / "wording_review.csv",
    index=False,
)


# --------------------------------------------------
# 12. FINAL VALIDATION
# --------------------------------------------------

print("\nFinal validation:")

assert len(output) == 430, "Expected exactly 430 employees."
assert output["employee_id"].nunique() == 430, "Duplicate employee IDs."
assert output.columns.tolist() == sample.columns.tolist()
assert output[
    ["top_reason_1", "top_reason_2", "top_reason_3"]
].notna().all().all()

print("Employee count:", len(output))
print("Output columns:", len(output.columns))
print("Risk band counts:")
print(output["risk_band"].value_counts())

print("\nFiles saved under:", REPORT_DIR)
print("Final CSV: attrition_risk_explanations.csv")
print("Sample: sample_10_rows.csv")
print("SHAP chart: shap_summary.png")
print("SHAP drivers: shap_top_drivers.csv")
print("Wording review: wording_review.csv")
print("\nTask 14 scoring and explanation generation completed.")
