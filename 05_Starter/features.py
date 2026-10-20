
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# Project paths, relative to the CortexHR repository root.
DATA_DIR = Path(__file__).resolve().parents[1] / "03_Data" / "csv"

TARGET = "left_within_12m"

LEAKAGE_COLUMNS = [
    "voluntary_left_within_12m",
    "exit_date",
    "resignation_date",
    "exit_reason",
    "exit_interview_done",
    "fnf_settlement_amount",
]

IDENTIFIER_COLUMNS = [
    "row_id",
    "employee_id",
    "observation_date",
    "source",
]


def _summarize_monthly(
    monthly: pd.DataFrame,
    observation_dates: pd.DataFrame,
    prefix: str,
) -> pd.DataFrame:
    """Summarize the latest three eligible months per employee."""

    data = monthly.copy()
    data["month"] = pd.to_datetime(data["month"], errors="coerce")

    observations = observation_dates.copy()
    observations["observation_date"] = pd.to_datetime(
        observations["observation_date"], errors="coerce"
    )

    # Keep only records available at each employee's observation date.
    data = data.merge(
        observations[["employee_id", "observation_date"]].drop_duplicates(),
        on="employee_id",
        how="inner",
    )
    data = data[data["month"] <= data["observation_date"]]

    # Reduce multiple records in the same employee-month to one row.
    numeric_columns = [
        c for c in data.select_dtypes(include="number").columns
        if c not in {"job_level"}
    ]
    categorical_columns = [
        c for c in data.select_dtypes(include=["object", "category"]).columns
        if c not in {
            "employee_id", "month", "observation_date",
            "attendance_feature_id", "payroll_item_id", "run_id",
        }
    ]

    aggregations = {c: "mean" for c in numeric_columns}
    aggregations.update({
        c: lambda s: s.dropna().iloc[-1] if not s.dropna().empty else pd.NA
        for c in categorical_columns
    })

    monthly = (
        data.groupby(["employee_id", "observation_date", "month"], as_index=False)
        .agg(aggregations)
        .sort_values(["employee_id", "observation_date", "month"])
    )

    # Keep the three most recent eligible months for each observation.
    monthly["_month_rank"] = (
        monthly.groupby(["employee_id", "observation_date"])["month"]
        .rank(method="first", ascending=False)
    )
    recent = monthly[monthly["_month_rank"] <= 3]

    # Average numeric monthly measures over those months.
    numeric_summary = (
        recent.groupby(["employee_id", "observation_date"])[numeric_columns]
        .mean()
    )
    numeric_summary.columns = [
        f"{prefix}_{column}_mean_3m" for column in numeric_summary.columns
    ]

    result = numeric_summary.reset_index()

    # For categorical fields, use the latest eligible month's value.
    if categorical_columns:
        latest = (
            recent.sort_values("month")
            .groupby(["employee_id", "observation_date"])
            .tail(1)[
                ["employee_id", "observation_date"] + categorical_columns
            ]
            .copy()
        )
        latest = latest.rename(
            columns={c: f"{prefix}_{c}_latest" for c in categorical_columns}
        )
        result = result.merge(
            latest, on=["employee_id", "observation_date"], how="left"
        )

    return result


def prepare_features(data_dir: Path = DATA_DIR):
    """Load source data, add safe monthly summaries, and separate X and y."""

    attrition = pd.read_csv(data_dir / "attrition_dataset.csv")
    attendance = pd.read_csv(data_dir / "attendance_monthly_features.csv")
    payroll = pd.read_csv(data_dir / "payroll_monthly_features.csv")

    attrition["observation_date"] = pd.to_datetime(
        attrition["observation_date"], errors="coerce"
    )

    # One summary per employee and observation date.
    observations = attrition[["employee_id", "observation_date"]].drop_duplicates()

    attendance_summary = _summarize_monthly(
        attendance, observations, "attendance"
    )
    payroll_summary = _summarize_monthly(
        payroll, observations, "payroll"
    )

    data = attrition.merge(
        attendance_summary,
        on=["employee_id", "observation_date"],
        how="left",
        validate="many_to_one",
    )
    data = data.merge(
        payroll_summary,
        on=["employee_id", "observation_date"],
        how="left",
        validate="many_to_one",
    )

    # Sensible engineered feature: share of scheduled days missed unpaid.
    scheduled_col = "attendance_scheduled_days_mean_3m"
    absence_col = "attendance_unpaid_absence_days_mean_3m"

    if scheduled_col in data.columns and absence_col in data.columns:
        denominator = data[scheduled_col].where(data[scheduled_col] > 0)

        data["attendance_unpaid_absence_rate_3m"] = (
            data[absence_col] / denominator
        )
    y = data[TARGET].copy()

    # Exclude target and all known leakage/identifier fields.
    drop_columns = [
        TARGET,
        *LEAKAGE_COLUMNS,
        *IDENTIFIER_COLUMNS,
    ]
    X = data.drop(columns=drop_columns, errors="ignore")

    # Explicit safety check.
    forbidden = set([TARGET, *LEAKAGE_COLUMNS, *IDENTIFIER_COLUMNS])
    assert not (set(X.columns) & forbidden), "Unsafe columns in X!"

    return X, y


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Build preprocessing that is fitted only on training data."""

    usable_columns = X.columns[X.notna().any()].tolist()
    X = X[usable_columns]

    numeric_columns = X.select_dtypes(include="number").columns.tolist()
    categorical_columns = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
    ])
