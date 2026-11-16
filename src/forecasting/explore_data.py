
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "03_Data" / "csv"
REPORT_DIR = PROJECT_ROOT / "reports" / "day16"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

history_path = DATA_DIR / "monthly_headcount_history.csv"
events_path = DATA_DIR / "workforce_events.csv"
sample_path = DATA_DIR / "sample_forecast.csv"

# --------------------------------------------------
# 2. LOAD DATASETS
# --------------------------------------------------

history = pd.read_csv(history_path)
events = pd.read_csv(events_path)
sample = pd.read_csv(sample_path)

# Convert date columns
history["month"] = pd.to_datetime(history["month"])
events["start_date"] = pd.to_datetime(events["start_date"])
events["end_date"] = pd.to_datetime(events["end_date"])
sample["forecast_month"] = pd.to_datetime(
    sample["forecast_month"]
)

# --------------------------------------------------
# 3. INSPECT HISTORY PERIOD
# --------------------------------------------------

print("\n========== HISTORY PERIOD ==========")

print("First month:", history["month"].min())
print("Last month:", history["month"].max())

print("\nDepartment counts:")
print(history["department_id"].value_counts())

print("\nSample forecast department counts:")
print(sample["department_id"].value_counts())

print("\nSample forecast metrics:")
print(sample["metric"].value_counts())

print("\nSample forecast months:")
print(
    sample["forecast_month"]
    .drop_duplicates()
    .sort_values()
    .to_list()
)

# --------------------------------------------------
# 4. SELECT COMPANY TOTAL
# --------------------------------------------------

company = (
    history[history["department_id"] == "ALL"]
    .copy()
    .sort_values("month")
    .reset_index(drop=True)
)

if company.empty:
    raise ValueError("No company-wide ALL records found.")

# Check for duplicate months
if company["month"].duplicated().any():
    raise ValueError("Duplicate company-wide months found.")

# Check monthly continuity
expected_months = pd.date_range(
    start=company["month"].min(),
    end=company["month"].max(),
    freq="MS"
)

actual_months = pd.DatetimeIndex(company["month"])

missing_months = expected_months.difference(actual_months)

print("\n========== MONTHLY CONTINUITY ==========")
print("Company-wide records:", len(company))
print("Expected months:", len(expected_months))
print("Missing months:", missing_months.tolist())

if len(missing_months) > 0:
    raise ValueError(
        "Missing months found. Investigate before forecasting."
    )

# --------------------------------------------------
# 5. SUMMARY STATISTICS
# --------------------------------------------------

print("\n========== HEADCOUNT SUMMARY ==========")

print(company["headcount_end"].describe())

print("\n========== EXITS SUMMARY ==========")

print(company["exits"].describe())

print("\n========== YEARLY SUMMARY ==========")

company["year"] = company["month"].dt.year

yearly_summary = (
    company.groupby("year")
    .agg(
        average_headcount=("headcount_end", "mean"),
        year_end_headcount=("headcount_end", "last"),
        total_hires=("hires", "sum"),
        total_exits=("exits", "sum"),
        average_exits=("exits", "mean")
    )
    .reset_index()
)

print(yearly_summary.to_string(index=False))

# --------------------------------------------------
# 6. MONTH-TO-MONTH CHANGES
# --------------------------------------------------

company["headcount_change"] = (
    company["headcount_end"].diff()
)

company["exit_change"] = company["exits"].diff()

print("\n========== LARGEST HEADCOUNT CHANGES ==========")

print(
    company.nlargest(5, "headcount_change")[
        ["month", "headcount_end", "headcount_change"]
    ].to_string(index=False)
)

print("\n========== LARGEST HEADCOUNT DECLINES ==========")

print(
    company.nsmallest(5, "headcount_change")[
        ["month", "headcount_end", "headcount_change"]
    ].to_string(index=False)
)

print("\n========== HIGHEST EXIT MONTHS ==========")

print(
    company.nlargest(5, "exits")[
        ["month", "headcount_end", "exits"]
    ].to_string(index=False)
)

# --------------------------------------------------
# 7. SAVE CLEAN MONTHLY SUMMARY
# --------------------------------------------------

summary_columns = [
    "month",
    "headcount_start",
    "headcount_end",
    "hires",
    "exits",
    "voluntary_exits",
    "transfers_in",
    "transfers_out",
    "hiring_drive_flag",
    "appraisal_cycle_flag",
    "financial_year_end_flag"
]

monthly_summary = company[summary_columns].copy()

monthly_summary.to_csv(
    REPORT_DIR / "monthly_history_summary.csv",
    index=False
)

# --------------------------------------------------
# 8. PLOT HISTORICAL HEADCOUNT AND EXITS
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(14, 9),
    sharex=True
)

axes[0].plot(
    company["month"],
    company["headcount_end"],
    marker="o",
    markersize=3,
    label="Company headcount"
)

axes[0].set_title("Monthly Company Headcount")
axes[0].set_ylabel("Number of employees")
axes[0].grid(True, alpha=0.3)
axes[0].legend()

axes[1].plot(
    company["month"],
    company["exits"],
    marker="o",
    markersize=3,
    label="Monthly exits"
)

axes[1].set_title("Monthly Employee Exits")
axes[1].set_xlabel("Month")
axes[1].set_ylabel("Number of exits")
axes[1].grid(True, alpha=0.3)
axes[1].legend()

plt.tight_layout()

plt.savefig(
    REPORT_DIR / "historical_trend.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("\nHistorical analysis completed.")
print("Saved:", REPORT_DIR / "monthly_history_summary.csv")
print("Saved:", REPORT_DIR / "historical_trend.png")
