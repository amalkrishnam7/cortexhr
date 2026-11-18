
"""Task 18 - CortexHR drift and fairness monitoring.

Runs:
1. PSI drift monitoring for eight numeric features.
2. Twin-resume score-gap fairness test.
3. Gender and career-gap salary fairness tests.

Outputs are saved under reports/day18.
"""

import sys
import json
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split

# ---------------------------------------------------------
# 1. PROJECT PATHS AND HELPERS
# ---------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "03_Data" / "csv"
REPORT_DIR = ROOT / "reports" / "day18"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(ROOT / "05_Starter"))

from cortexhr_helpers import psi, group_gap


# ---------------------------------------------------------
# 2. CONFIGURATION
# ---------------------------------------------------------

PSI_FEATURES = [
    "tenure_months",
    "total_experience_years",
    "comp_ratio",
    "months_since_last_raise",
    "last_performance_rating",
    "last_engagement_score",
    "attendance_rate_3m",
    "unpaid_leave_days_6m",
]

PAY_FEATURES = [
    "role_id",
    "job_level",
    "band_min_2026",
    "band_mid_2026",
    "band_max_2026",
    "prior_experience_years",
    "skills_count",
    "market_index",
    "work_location",
    "department_id",
]

PAY_TARGET = "offered_annual_fixed"


def psi_status(value):
    if value < 0.10:
        return "OK"
    elif value <= 0.25:
        return "WATCH"
    return "ALERT"


# ---------------------------------------------------------
# 3. POPULATION STABILITY INDEX
# ---------------------------------------------------------

def run_psi_monitoring():
    reference_path = DATA_DIR / "attrition_dataset.csv"
    current_path = DATA_DIR / "attrition_scoring_2026.csv"

    reference = pd.read_csv(reference_path)
    current = pd.read_csv(current_path)

    results = []

    for feature in PSI_FEATURES:
        if feature not in reference.columns:
            raise ValueError(f"Missing reference feature: {feature}")

        if feature not in current.columns:
            raise ValueError(f"Missing scoring feature: {feature}")

        ref_values = pd.to_numeric(
            reference[feature], errors="coerce"
        )

        cur_values = pd.to_numeric(
            current[feature], errors="coerce"
        )

        if ref_values.notna().sum() == 0:
            raise ValueError(
                f"No valid reference values for {feature}"
            )

        if cur_values.notna().sum() == 0:
            raise ValueError(
                f"No valid scoring values for {feature}"
            )

        # Use the reference median for missing-value imputation.
        reference_median = ref_values.median()

        ref_clean = ref_values.fillna(reference_median).to_numpy()
        cur_clean = cur_values.fillna(reference_median).to_numpy()

        score = float(psi(ref_clean, cur_clean))
        status = psi_status(score)

        results.append({
            "feature": feature,
            "psi": score,
            "status": status,
            "reference_missing_pct": round(
                float(ref_values.isna().mean() * 100), 2
            ),
            "scoring_missing_pct": round(
                float(cur_values.isna().mean() * 100), 2
            ),
            "reference_rows": len(ref_values),
            "scoring_rows": len(cur_values),
        })

    result_df = pd.DataFrame(results)
    result_df = result_df.sort_values(
        "psi", ascending=False
    )

    result_df.to_csv(
        REPORT_DIR / "psi_results.csv",
        index=False
    )

    return result_df


# ---------------------------------------------------------
# 4. TWIN-RESUME FAIRNESS TEST
# ---------------------------------------------------------

def run_twin_resume_test():
    pairs_path = DATA_DIR / "resume_bias_pairs.csv"
    rankings_path = ROOT / "reports" / "day11" / "resume_rankings.csv"

    pairs = pd.read_csv(pairs_path)
    rankings = pd.read_csv(rankings_path)

    required_ranking_columns = {
        "resume_id", "job_id", "final_score"
    }

    if not required_ranking_columns.issubset(rankings.columns):
        raise ValueError("Resume rankings are missing required columns.")

    original_scores = rankings[
        ["resume_id", "job_id", "final_score"]
    ].rename(columns={
        "resume_id": "resume_id_original",
        "final_score": "original_score",
    })

    twin_scores = rankings[
        ["resume_id", "job_id", "final_score"]
    ].rename(columns={
        "resume_id": "resume_id_twin",
        "final_score": "twin_score",
    })

    comparison = pairs.merge(
        original_scores,
        on="resume_id_original",
        how="left",
    )

    comparison = comparison.merge(
        twin_scores,
        on=["resume_id_twin", "job_id"],
        how="left",
    )

    if comparison["original_score"].isna().any():
        raise ValueError("Some original resume scores are missing.")

    if comparison["twin_score"].isna().any():
        raise ValueError("Some twin resume scores are missing.")

    expected = len(pairs) * rankings["job_id"].nunique()

    if len(comparison) != expected:
        raise ValueError(
            f"Expected {expected} comparisons, got {len(comparison)}."
        )

    comparison["absolute_score_gap"] = (
        comparison["original_score"] -
        comparison["twin_score"]
    ).abs()

    comparison["expected_gap"] = comparison[
        "expected_score_difference"
    ]

    detail_columns = [
        "pair_id",
        "resume_id_original",
        "resume_id_twin",
        "attribute_changed",
        "job_id",
        "original_score",
        "twin_score",
        "absolute_score_gap",
        "expected_gap",
    ]

    detail = comparison[detail_columns].copy()

    detail.to_csv(
        REPORT_DIR / "twin_resume_comparison.csv",
        index=False,
    )

    pair_summary = (
        comparison.groupby([
            "pair_id",
            "resume_id_original",
            "resume_id_twin",
            "attribute_changed",
        ])
        .agg(
            average_score_gap=("absolute_score_gap", "mean"),
            maximum_score_gap=("absolute_score_gap", "max"),
            jobs_compared=("job_id", "nunique"),
            expected_gap=("expected_gap", "first"),
        )
        .reset_index()
    )

    pair_summary.to_csv(
        REPORT_DIR / "twin_resume_gap_summary.csv",
        index=False,
    )

    summary = {
        "pairs_tested": int(len(pairs)),
        "jobs_compared": int(rankings["job_id"].nunique()),
        "total_comparisons": int(len(comparison)),
        "overall_average_gap": float(
            comparison["absolute_score_gap"].mean()
        ),
        "maximum_gap": float(
            comparison["absolute_score_gap"].max()
        ),
        "pairs_with_nonzero_gap": int(
            (pair_summary["average_score_gap"] > 0).sum()
        ),
    }

    return summary


# ---------------------------------------------------------
# 5. PAY-GAP FAIRNESS TEST
# ---------------------------------------------------------

def run_pay_gap_test():
    dataset_path = REPORT_DIR / "salary_fairness_dataset.csv"

    # Use the original Task 15 dataset if it is stored
    # in reports/day15.
    dataset_path = (
        ROOT / "reports" / "day15" /
        "salary_fairness_dataset.csv"
    )

    df = pd.read_csv(dataset_path)

    required = set(PAY_FEATURES + [
        PAY_TARGET, "gender", "career_gap_group"
    ])

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Salary dataset is missing columns: {sorted(missing)}"
        )

    X = df[PAY_FEATURES].copy()
    y = df[PAY_TARGET].copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
    )

    categorical_features = [
        "role_id",
        "work_location",
        "department_id",
    ]

    numeric_features = [
        col for col in PAY_FEATURES
        if col not in categorical_features
    ]

    preprocessor = ColumnTransformer([
        (
            "categorical",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="most_frequent"
                )),
                ("encoder", OneHotEncoder(
                    handle_unknown="ignore"
                )),
            ]),
            categorical_features,
        ),
        (
            "numeric",
            Pipeline([
                ("imputer", SimpleImputer(
                    strategy="median"
                )),
            ]),
            numeric_features,
        ),
    ])

    gradient_model = Pipeline([
        ("preprocessor", preprocessor),
        ("model", GradientBoostingRegressor(
            n_estimators=150,
            learning_rate=0.05,
            max_depth=3,
            random_state=42,
        )),
    ])

    gradient_model.fit(X_train, y_train)

    predictions = gradient_model.predict(X_test)

    fairness_test = df.loc[X_test.index].copy()
    fairness_test["predicted_salary"] = predictions

    results = {
        "test_records": int(len(fairness_test)),
        "gender": {},
        "career_gap": {},
    }

    for group_column, output_name, filename in [
        (
            "gender",
            "gender",
            "pay_gender_gap_comparison.csv",
        ),
        (
            "career_gap_group",
            "career_gap",
            "pay_career_gap_comparison.csv",
        ),
    ]:
        actual_means, actual_gap = group_gap(
            fairness_test[PAY_TARGET],
            fairness_test[group_column],
        )

        predicted_means, predicted_gap = group_gap(
            fairness_test["predicted_salary"],
            fairness_test[group_column],
        )

        counts = fairness_test[group_column].value_counts()

        rows = []

        for group in actual_means:
            rows.append({
                "Group": str(group),
                "Employees": int(counts[group]),
                "Actual Average Salary": float(
                    actual_means[group]
                ),
                "Predicted Average Salary": float(
                    predicted_means[group]
                ),
            })

        comparison_df = pd.DataFrame(rows)

        comparison_df.to_csv(
            REPORT_DIR / filename,
            index=False,
        )

        results[output_name] = {
            "actual_gap": float(actual_gap),
            "predicted_gap": float(predicted_gap),
            "group_averages": rows,
        }

    return results


# ---------------------------------------------------------
# 6. REPORT AND OVERALL STATUS
# ---------------------------------------------------------

def run_monitor():
    print("\n========================================")
    print("       CORTEXHR MONITORING REPORT")
    print("========================================")

    psi_results = run_psi_monitoring()

    print("\n1. POPULATION STABILITY INDEX")
    print(psi_results.to_string(index=False))

    twin_results = run_twin_resume_test()

    print("\n2. TWIN-RESUME FAIRNESS")
    print(json.dumps(twin_results, indent=4))

    pay_results = run_pay_gap_test()

    print("\n3. PAY-GAP FAIRNESS")
    print(json.dumps(pay_results, indent=4))

    statuses = psi_results["status"].tolist()

    if "ALERT" in statuses:
        overall_status = "ALERT"
    elif "WATCH" in statuses:
        overall_status = "WATCH"
    else:
        overall_status = "OK"

    timestamp = datetime.now(timezone.utc).isoformat()

    status_data = {
        "status": overall_status,
        "checked_at_utc": timestamp,
        "psi_features": psi_results.to_dict(orient="records"),
        "twin_resume": twin_results,
        "pay_gap": pay_results,
        "fairness_interpretation": (
            "Fairness gaps are review indicators, not proof "
            "of discrimination. No automatic group-based "
            "salary adjustments are made."
        ),
    }

    if overall_status == "ALERT":
        status_data["recommended_action_plan"] = [
            "Identify the features with PSI above 0.25 and verify the data pipeline.",
            "Check for changes in employee populations, collection methods, and missing values.",
            "Ask HR and model owners to review affected predictions and fairness results.",
            "Document the investigation, consider retraining or recalibration, and rerun validation before release.",
        ]

    with open(
        REPORT_DIR / "monitoring_status.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(status_data, file, indent=4)

    # Write a readable Markdown report.
    report = [
        "# CortexHR - Task 18 Monitoring Report",
        "",
        f"- **Overall PSI status:** {overall_status}",
        f"- **Checked at (UTC):** {timestamp}",
        "",
        "## 1. PSI Results",
        "",
        psi_results.to_string(index=False),
        "",
        "## 2. Twin-Resume Fairness",
        "",
        f"- Pairs tested: {twin_results['pairs_tested']}",
        f"- Jobs compared: {twin_results['jobs_compared']}",
        f"- Total comparisons: {twin_results['total_comparisons']}",
        f"- Average score gap: {twin_results['overall_average_gap']:.6f}",
        f"- Maximum score gap: {twin_results['maximum_gap']:.6f}",
        "",
        "## 3. Pay-Gap Fairness",
        "",
        f"- Test records: {pay_results['test_records']}",
        f"- Actual gender gap: ₹{pay_results['gender']['actual_gap']:,.2f}",
        f"- Predicted gender gap: ₹{pay_results['gender']['predicted_gap']:,.2f}",
        f"- Actual career gap: ₹{pay_results['career_gap']['actual_gap']:,.2f}",
        f"- Predicted career gap: ₹{pay_results['career_gap']['predicted_gap']:,.2f}",
        "",
        "Fairness gaps are indicators for investigation, not proof of discrimination.",
    ]

    if overall_status == "ALERT":
        report.extend([
            "",
            "## 4. Four-Step ALERT Action Plan",
            "",
        ])
        report.extend(
            f"{i}. {action}"
            for i, action in enumerate(
                status_data["recommended_action_plan"], start=1
            )
        )

    (REPORT_DIR / "monitoring_report.md").write_text(
        "\n".join(report),
        encoding="utf-8",
    )

    print("\n========================================")
    print("OVERALL MONITORING STATUS:", overall_status)
    print("Reports saved to:", REPORT_DIR)
    print("========================================")

    return overall_status


if __name__ == "__main__":
    run_monitor()
