
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "03_Data" / "csv"
REPORT_DIR = ROOT / "reports" / "day16"

forecast_path = REPORT_DIR / "six_month_forecast.csv"
exits_path = REPORT_DIR / "six_month_exits_forecast.csv"
sample_path = DATA_DIR / "sample_forecast.csv"
backtest_path = REPORT_DIR / "backtest_results.csv"

forecast = pd.read_csv(forecast_path)
exits = pd.read_csv(exits_path)
sample = pd.read_csv(sample_path)
backtest = pd.read_csv(backtest_path)

checks = {}

# 1. Exact columns
checks["columns_match_sample"] = (
    forecast.columns.tolist() == sample.columns.tolist()
)

# 2. Exact row count
checks["row_count_matches_sample"] = (
    len(forecast) == len(sample)
)

# 3. Forecast months
months = sorted(forecast["forecast_month"].unique())

checks["six_forecast_months"] = len(months) == 6

# 4. Department coverage
expected_departments = {
    "ALL", "D01", "D02", "D03", "D04",
    "D05", "D06", "D07", "D08", "D09", "D10"
}

actual_departments = set(forecast["department_id"])

checks["department_coverage_matches"] = (
    actual_departments == expected_departments
)

# 5. Expected metrics
checks["headcount_rows"] = (
    int((forecast["metric"] == "headcount_end").sum()) == 66
)

checks["attrition_rows"] = (
    int(
        (
            forecast["metric"]
            == "attrition_rate_monthly_pct"
        ).sum()
    ) == 6
)

# 6. No missing values
checks["no_missing_values"] = (
    not forecast.isnull().any().any()
    and not exits.isnull().any().any()
)

# 7. Unique forecast IDs
checks["unique_forecast_ids"] = (
    forecast["forecast_id"].is_unique
    and exits["forecast_id"].is_unique
)

# 8. Valid intervals
checks["valid_80_intervals"] = (
    (
        forecast["lower_80"]
        <= forecast["forecast_value"]
    ).all()
    and (
        forecast["forecast_value"]
        <= forecast["upper_80"]
    ).all()
    and (
        exits["lower_80"]
        <= exits["forecast_value"]
    ).all()
    and (
        exits["forecast_value"]
        <= exits["upper_80"]
    ).all()
)

# 9. Non-negative forecasts
checks["non_negative_forecasts"] = (
    (forecast["forecast_value"] >= 0).all()
    and (exits["forecast_value"] >= 0).all()
)

# 10. Backtest contains both methods and metrics
checks["backtest_has_both_methods"] = (
    set(backtest["method"])
    == {"Seasonal baseline", "SARIMAX with events"}
)

checks["backtest_has_both_targets"] = (
    set(backtest["metric"])
    == {"headcount_end", "exits"}
)

# 11. Training cutoff
checks["trained_through_september_2026"] = (
    set(forecast["trained_through"]) == {"2026-09"}
)

# Print results
print("\n========== TASK 16 FINAL CHECKER ==========\n")

for name, passed in checks.items():
    print(f"{name}: {'PASS' if passed else 'FAIL'}")

passed_count = sum(checks.values())
total_count = len(checks)

print(f"\nPassed: {passed_count}/{total_count}")


# Convert NumPy/Pandas Boolean values to Python bool
safe_checks = {
    name: bool(result)
    for name, result in checks.items()
}

with open(
    REPORT_DIR / "forecast_validation.json",
    "w",
    encoding="utf-8"
) as f:
    json.dump(
        {
            "checks": safe_checks,
            "passed": int(passed_count),
            "total": int(total_count),
            "overall_status": (
                "PASS"
                if all(safe_checks.values())
                else "REVIEW REQUIRED"
            )
        },
        f,
        indent=4
    )

if not all(safe_checks.values()):
    raise SystemExit(
        "Some validation checks failed. Review the output."
    )

print("\nAll final forecast checks passed.")
print("Validation report saved successfully.")


if not all(checks.values()):
    raise SystemExit(
        "Some validation checks failed. Review the output."
    )

print("\nAll final forecast checks passed.")
