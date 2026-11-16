
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from forecast_utils import seasonal_trend_forecast

# --------------------------------------------------
# 1. PROJECT PATHS AND SETTINGS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "03_Data" / "csv"
REPORT_DIR = ROOT / "reports" / "day16"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

HORIZON = 6
CONFIDENCE_Z = 1.281551565545

MODEL_VERSION = "seasonal-trend-baseline-0.1"

METHOD = (
    "linear trend (36m) + "
    "half-strength seasonality"
)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

history = pd.read_csv(
    DATA_DIR / "monthly_headcount_history.csv"
)

events = pd.read_csv(
    DATA_DIR / "workforce_events.csv"
)

sample = pd.read_csv(
    DATA_DIR / "sample_forecast.csv"
)

history["month"] = pd.to_datetime(history["month"])

events["start_date"] = pd.to_datetime(
    events["start_date"]
)

events["end_date"] = pd.to_datetime(
    events["end_date"]
)

sample["forecast_month"] = pd.to_datetime(
    sample["forecast_month"]
)

# --------------------------------------------------
# 3. CHECK SAMPLE FORECAST SCHEMA
# --------------------------------------------------

expected_columns = sample.columns.tolist()

required_columns = [
    "forecast_id",
    "metric",
    "department_id",
    "forecast_month",
    "forecast_value",
    "lower_80",
    "upper_80",
    "method",
    "trained_through",
    "model_version"
]

if expected_columns != required_columns:
    raise ValueError(
        "Sample forecast columns do not match "
        "the expected Task 16 schema."
    )

forecast_months = (
    sample["forecast_month"]
    .drop_duplicates()
    .sort_values()
    .reset_index(drop=True)
)

if len(forecast_months) != HORIZON:
    raise ValueError(
        "Sample does not contain six forecast months."
    )

# --------------------------------------------------
# 4. PREPARE HISTORY
# --------------------------------------------------

history = history.sort_values(
    ["department_id", "month"]
)

departments = [
    "ALL",
    "D01",
    "D02",
    "D03",
    "D04",
    "D05",
    "D06",
    "D07",
    "D08",
    "D09",
    "D10"
]

trained_through = history["month"].max()

if trained_through != pd.Timestamp("2026-09-01"):
    raise ValueError(
        "Unexpected training cutoff. "
        "Check the historical data."
    )

# --------------------------------------------------
# 5. FORECAST FUNCTION WITH 80% INTERVAL
# --------------------------------------------------

def forecast_series(series, periods=6):

    series = series.dropna().astype(float)

    result = seasonal_trend_forecast(
        series,
        periods=periods,
        window=36,
        seasonal_strength=0.5
    )

    values = result["forecast"].to_numpy()

    residual_std = float(
        result["residual_std"].iloc[0]
    )

    # Approximate prediction intervals.
    # Uncertainty increases with forecast horizon.
    horizon_steps = np.arange(1, periods + 1)

    uncertainty = (
        CONFIDENCE_Z
        * residual_std
        * np.sqrt(1 + horizon_steps / 36)
    )

    lower = np.maximum(
        0,
        values - uncertainty
    )

    upper = np.maximum(
        lower,
        values + uncertainty
    )

    return pd.DataFrame({
        "forecast_value": np.maximum(0, values),
        "lower_80": lower,
        "upper_80": upper
    }, index=result.index)


# --------------------------------------------------
# 6. FORECAST HEADCOUNT AND EXITS
# --------------------------------------------------

headcount_results = {}
exit_results = {}

for department in departments:

    department_data = (
        history[
            history["department_id"] == department
        ]
        .copy()
        .sort_values("month")
        .set_index("month")
    )

    if len(department_data) < 36:
        raise ValueError(
            f"Insufficient history for {department}"
        )

    headcount_forecast = forecast_series(
        department_data["headcount_end"],
        HORIZON
    )

    exits_forecast = forecast_series(
        department_data["exits"],
        HORIZON
    )

    headcount_results[department] = headcount_forecast
    exit_results[department] = exits_forecast

# --------------------------------------------------
# 7. CREATE MAIN SAMPLE-COMPATIBLE OUTPUT
# --------------------------------------------------

main_rows = []
exit_rows = []

forecast_counter = 1
exit_counter = 1

for department in departments:

    hc = headcount_results[department]
    ex = exit_results[department]

    # Headcount forecast rows
    for month in forecast_months:

        main_rows.append({
            "forecast_id": f"FC-{forecast_counter:04d}",
            "metric": "headcount_end",
            "department_id": department,
            "forecast_month": month.strftime("%Y-%m-%d"),
            "forecast_value": hc.loc[month, "forecast_value"],
            "lower_80": hc.loc[month, "lower_80"],
            "upper_80": hc.loc[month, "upper_80"],
            "method": METHOD,
            "trained_through": trained_through.strftime("%Y-%m"),
            "model_version": MODEL_VERSION
        })

        forecast_counter += 1

        # Supporting exits forecast
        exit_rows.append({
            "forecast_id": f"EX-{exit_counter:04d}",
            "metric": "exits",
            "department_id": department,
            "forecast_month": month.strftime("%Y-%m-%d"),
            "forecast_value": ex.loc[month, "forecast_value"],
            "lower_80": ex.loc[month, "lower_80"],
            "upper_80": ex.loc[month, "upper_80"],
            "method": METHOD,
            "trained_through": trained_through.strftime("%Y-%m"),
            "model_version": MODEL_VERSION
        })

        exit_counter += 1

# --------------------------------------------------
# 8. CALCULATE COMPANY ATTRITION RATE
# --------------------------------------------------

company_history = (
    history[history["department_id"] == "ALL"]
    .sort_values("month")
    .set_index("month")
)

previous_headcount = float(
    company_history["headcount_end"].iloc[-1]
)

company_hc = headcount_results["ALL"]
company_exits = exit_results["ALL"]

for month in forecast_months:

    # Starting headcount for this month
    starting_headcount = max(
        previous_headcount,
        1
    )

    attrition_value = (
        company_exits.loc[month, "forecast_value"]
        / starting_headcount
        * 100
    )

    attrition_lower = (
        company_exits.loc[month, "lower_80"]
        / starting_headcount
        * 100
    )

    attrition_upper = (
        company_exits.loc[month, "upper_80"]
        / starting_headcount
        * 100
    )

    main_rows.append({
        "forecast_id": f"FC-{forecast_counter:04d}",
        "metric": "attrition_rate_monthly_pct",
        "department_id": "ALL",
        "forecast_month": month.strftime("%Y-%m-%d"),
        "forecast_value": attrition_value,
        "lower_80": attrition_lower,
        "upper_80": attrition_upper,
        "method": METHOD,
        "trained_through": trained_through.strftime("%Y-%m"),
        "model_version": MODEL_VERSION
    })

    forecast_counter += 1

    # Next month's starting headcount is the
    # previous month's forecast headcount
    previous_headcount = float(
        company_hc.loc[month, "forecast_value"]
    )

# --------------------------------------------------
# 9. SAVE FORECAST FILES
# --------------------------------------------------

forecast_df = pd.DataFrame(
    main_rows,
    columns=required_columns
)

exits_df = pd.DataFrame(exit_rows)

forecast_df.to_csv(
    REPORT_DIR / "six_month_forecast.csv",
    index=False
)

exits_df.to_csv(
    REPORT_DIR / "six_month_exits_forecast.csv",
    index=False
)

# --------------------------------------------------
# 10. VALIDATE FORECAST OUTPUT
# --------------------------------------------------

print("\n========== FORECAST VALIDATION ==========")

print("Main forecast rows:", len(forecast_df))
print("Expected rows:", len(sample))

print("\nOutput columns:")
print(forecast_df.columns.tolist())

print("\nMetric counts:")
print(forecast_df["metric"].value_counts())

print("\nDepartment counts:")
print(forecast_df["department_id"].value_counts())

print("\nForecast months:")
print(
    forecast_df["forecast_month"]
    .drop_duplicates()
    .tolist()
)

assert len(forecast_df) == len(sample)

assert forecast_df.columns.tolist() == expected_columns

assert not forecast_df.isnull().any().any()

assert (
    forecast_df["lower_80"]
    <= forecast_df["forecast_value"]
).all()

assert (
    forecast_df["forecast_value"]
    <= forecast_df["upper_80"]
).all()

assert len(exits_df) == 66

print("\nAll forecast validation checks passed.")

# --------------------------------------------------
# 11. CREATE FORECAST CHART
# --------------------------------------------------

fig, axes = plt.subplots(
    2,
    1,
    figsize=(14, 10)
)

# Company headcount
company_history = company_history.sort_index()

axes[0].plot(
    company_history.index,
    company_history["headcount_end"],
    label="Historical headcount",
    marker="o",
    markersize=3
)

axes[0].plot(
    company_hc.index,
    company_hc["forecast_value"],
    label="Forecast headcount",
    marker="o",
    linestyle="--"
)

axes[0].fill_between(
    company_hc.index,
    company_hc["lower_80"],
    company_hc["upper_80"],
    alpha=0.2,
    label="80% prediction interval"
)

axes[0].axvline(
    trained_through,
    linestyle=":",
    label="Forecast starts"
)

axes[0].set_title("Company Headcount: Six-Month Forecast")
axes[0].set_ylabel("Employees")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

# Company exits
axes[1].plot(
    company_history.index,
    company_history["exits"],
    label="Historical exits",
    marker="o",
    markersize=3
)

axes[1].plot(
    company_exits.index,
    company_exits["forecast_value"],
    label="Forecast exits",
    marker="o",
    linestyle="--"
)

axes[1].fill_between(
    company_exits.index,
    company_exits["lower_80"],
    company_exits["upper_80"],
    alpha=0.2,
    label="80% prediction interval"
)

axes[1].axvline(
    trained_through,
    linestyle=":",
    label="Forecast starts"
)

axes[1].set_title("Company Employee Exits: Six-Month Forecast")
axes[1].set_ylabel("Exits")
axes[1].set_xlabel("Month")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "forecast_chart.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

# --------------------------------------------------
# 12. SAVE FORECAST METADATA
# --------------------------------------------------

metadata = {
    "model_version": MODEL_VERSION,
    "method": METHOD,
    "trained_through": trained_through.strftime("%Y-%m"),
    "forecast_months": [
        month.strftime("%Y-%m")
        for month in forecast_months
    ],
    "prediction_interval": "80%",
    "training_window_months": 36,
    "future_events_assumed": "No known future events"
}

with open(
    REPORT_DIR / "forecast_metadata.json",
    "w",
    encoding="utf-8"
) as file:
    json.dump(metadata, file, indent=4)

print("\n========== FORECAST COMPLETED ==========")

print("Saved main forecast:")
print(REPORT_DIR / "six_month_forecast.csv")

print("\nSaved exits forecast:")
print(REPORT_DIR / "six_month_exits_forecast.csv")

print("\nSaved forecast chart:")
print(REPORT_DIR / "forecast_chart.png")

print("\nSaved metadata:")
print(REPORT_DIR / "forecast_metadata.json")
