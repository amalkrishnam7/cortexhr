
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "03_Data" / "csv"
REPORT_DIR = ROOT / "reports" / "day16"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# Load data
history = pd.read_csv(DATA_DIR / "monthly_headcount_history.csv")
events = pd.read_csv(DATA_DIR / "workforce_events.csv")
sample = pd.read_csv(DATA_DIR / "sample_forecast.csv")

# Convert dates
history["month"] = pd.to_datetime(history["month"])
events["start_date"] = pd.to_datetime(events["start_date"])
events["end_date"] = pd.to_datetime(events["end_date"])
sample["forecast_month"] = pd.to_datetime(
    sample["forecast_month"]
)

# --------------------------------------------------
# 1. PRINT ALL WORKFORCE EVENTS
# --------------------------------------------------

print("\n========== ALL WORKFORCE EVENTS ==========\n")

print(
    events[
        [
            "event_id",
            "start_date",
            "end_date",
            "department_id",
            "event_name",
            "description"
        ]
    ].to_string(index=False)
)

# --------------------------------------------------
# 2. COMPANY-WIDE HISTORY
# --------------------------------------------------

company = (
    history[history["department_id"] == "ALL"]
    .copy()
    .sort_values("month")
)

# --------------------------------------------------
# 3. MONTH-OF-YEAR SEASONALITY
# --------------------------------------------------

company["calendar_month"] = company["month"].dt.month

seasonality = (
    company.groupby("calendar_month")
    .agg(
        average_headcount=("headcount_end", "mean"),
        average_hires=("hires", "mean"),
        average_exits=("exits", "mean"),
        headcount_observations=("headcount_end", "count")
    )
    .reset_index()
)

print("\n========== MONTHLY SEASONAL PATTERN ==========\n")
print(seasonality.round(2).to_string(index=False))

seasonality.to_csv(
    REPORT_DIR / "monthly_seasonality_summary.csv",
    index=False
)

# --------------------------------------------------
# 4. EVENTS OVERLAPPING WITH MONTHLY HISTORY
# --------------------------------------------------

event_results = []

for _, event in events.iterrows():

    # Find months affected by this event
    affected = company[
        (company["month"] <= event["end_date"])
        &
        (
            company["month"] + pd.offsets.MonthEnd(0)
            >= event["start_date"]
        )
    ].copy()

    for _, row in affected.iterrows():

        event_results.append({
            "event_id": event["event_id"],
            "event_name": event["event_name"],
            "department_id": event["department_id"],
            "month": row["month"],
            "headcount_end": row["headcount_end"],
            "hires": row["hires"],
            "exits": row["exits"]
        })

event_history = pd.DataFrame(event_results)

print("\n========== COMPANY EVENTS AND THEIR MONTHS ==========\n")

if not event_history.empty:
    print(event_history.to_string(index=False))

    event_history.to_csv(
        REPORT_DIR / "event_impact_history.csv",
        index=False
    )
else:
    print("No overlapping company-wide events found.")

# --------------------------------------------------
# 5. SAMPLE FORECAST STRUCTURE
# --------------------------------------------------

print("\n========== SAMPLE FORECAST STRUCTURE ==========\n")

sample_summary = (
    sample.groupby(["metric", "department_id"])
    .size()
    .reset_index(name="number_of_forecasts")
)

print(sample_summary.to_string(index=False))

print("\nExpected output columns:")
print(sample.columns.tolist())

# Save exact expected schema
pd.DataFrame({
    "column_name": sample.columns,
    "data_type": sample.dtypes.astype(str).values
}).to_csv(
    REPORT_DIR / "sample_forecast_schema.csv",
    index=False
)

# --------------------------------------------------
# 6. CHECK EVENT TYPES
# --------------------------------------------------

print("\n========== EVENT TYPES ==========\n")
print(events["event_name"].value_counts())

print("\nEvent and seasonal analysis completed.")

print("Saved:")
print("- monthly_seasonality_summary.csv")
print("- event_impact_history.csv")
print("- sample_forecast_schema.csv")
