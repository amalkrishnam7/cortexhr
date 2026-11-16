
from pathlib import Path
import warnings

import numpy as np
import pandas as pd

from statsmodels.tsa.statespace.sarimax import SARIMAX

from forecast_utils import (
    seasonal_trend_forecast,
    calculate_metrics
)

warnings.filterwarnings("ignore")

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "03_Data" / "csv"
REPORT_DIR = ROOT / "reports" / "day16"

REPORT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

history = pd.read_csv(
    DATA_DIR / "monthly_headcount_history.csv"
)

events = pd.read_csv(
    DATA_DIR / "workforce_events.csv"
)

history["month"] = pd.to_datetime(history["month"])

events["start_date"] = pd.to_datetime(
    events["start_date"]
)

events["end_date"] = pd.to_datetime(
    events["end_date"]
)

# Company-wide data
company = (
    history[history["department_id"] == "ALL"]
    .copy()
    .sort_values("month")
    .set_index("month")
)

# --------------------------------------------------
# 3. CREATE EVENT INDICATORS
# --------------------------------------------------

def create_event_features(dates, events):

    features = pd.DataFrame(
        0,
        index=pd.DatetimeIndex(dates),
        columns=["hiring_event", "policy_event"]
    )

    for _, event in events.iterrows():

        event_name = event["event_name"].lower()

        if any(word in event_name for word in [
            "freeze",
            "hiring",
            "scale-up",
            "build-out",
            "expansion"
        ]):
            column = "hiring_event"

        else:
            column = "policy_event"

        # Mark every month overlapped by the event
        for month in features.index:

            month_end = month + pd.offsets.MonthEnd(0)

            if (
                month <= event["end_date"]
                and month_end >= event["start_date"]
            ):
                features.loc[month, column] = 1

    return features.astype(float)


event_features = create_event_features(
    company.index,
    events
)

print("\n========== EVENT FEATURES ==========")
print(event_features.sum())

# --------------------------------------------------
# 4. BACKTEST SETTINGS
# --------------------------------------------------

HOLDOUT_MONTHS = 6

train_end = len(company) - HOLDOUT_MONTHS

train = company.iloc[:train_end].copy()
test = company.iloc[train_end:].copy()

train_dates = train.index
test_dates = test.index

print("\n========== BACKTEST PERIOD ==========")

print("Training starts:", train.index.min())
print("Training ends:", train.index.max())
print("Testing starts:", test.index.min())
print("Testing ends:", test.index.max())

# --------------------------------------------------
# 5. FUNCTION TO FIT SARIMAX
# --------------------------------------------------

def fit_sarimax(train_series, train_exog, future_exog):

    model = SARIMAX(
        train_series,
        exog=train_exog,
        order=(1, 1, 1),
        seasonal_order=(1, 0, 0, 12),
        trend="t",
        enforce_stationarity=False,
        enforce_invertibility=False
    )

    fitted = model.fit(
        disp=False,
        maxiter=200
    )

    forecast_result = fitted.get_forecast(
        steps=len(future_exog),
        exog=future_exog
    )

    return forecast_result


# --------------------------------------------------
# 6. BACKTEST HEADCOUNT AND EXITS
# --------------------------------------------------

metrics_results = []
prediction_results = []

for metric in ["headcount_end", "exits"]:

    print(f"\n========== BACKTESTING {metric} ==========")

    train_series = train[metric].astype(float)
    actual = test[metric].astype(float)

    # ----------------------------------------------
    # A. SEASONAL BASELINE
    # ----------------------------------------------

    baseline_result = seasonal_trend_forecast(
        train_series,
        periods=HOLDOUT_MONTHS,
        window=36,
        seasonal_strength=0.5
    )

    baseline_prediction = baseline_result[
        "forecast"
    ].clip(lower=0)

    baseline_scores = calculate_metrics(
        actual,
        baseline_prediction
    )

    metrics_results.append({
        "metric": metric,
        "method": "Seasonal baseline",
        "MAE": baseline_scores["MAE"],
        "RMSE": baseline_scores["RMSE"]
    })

    # ----------------------------------------------
    # B. SARIMAX WITH EVENTS
    # ----------------------------------------------

    train_exog = event_features.loc[train_dates]
    test_exog = event_features.loc[test_dates]

    sarimax_result = fit_sarimax(
        train_series,
        train_exog,
        test_exog
    )

    sarimax_prediction = pd.Series(
        np.asarray(sarimax_result.predicted_mean),
        index=test_dates
    ).clip(lower=0)

    sarimax_scores = calculate_metrics(
        actual,
        sarimax_prediction
    )

    metrics_results.append({
        "metric": metric,
        "method": "SARIMAX with events",
        "MAE": sarimax_scores["MAE"],
        "RMSE": sarimax_scores["RMSE"]
    })

    # ----------------------------------------------
    # C. SAVE MONTHLY PREDICTIONS
    # ----------------------------------------------

    for date in test_dates:

        prediction_results.append({
            "month": date,
            "metric": metric,
            "actual": actual.loc[date],
            "baseline_prediction": baseline_prediction.loc[date],
            "sarimax_prediction": sarimax_prediction.loc[date]
        })

    print("\nBaseline:", baseline_scores)
    print("SARIMAX:", sarimax_scores)

# --------------------------------------------------
# 7. SAVE BACKTEST RESULTS
# --------------------------------------------------

metrics_df = pd.DataFrame(metrics_results)

predictions_df = pd.DataFrame(prediction_results)

metrics_df.to_csv(
    REPORT_DIR / "backtest_results.csv",
    index=False
)

predictions_df.to_csv(
    REPORT_DIR / "backtest_monthly_predictions.csv",
    index=False
)

print("\n========== FINAL BACKTEST RESULTS ==========")

print(metrics_df.round(3).to_string(index=False))

print("\nMonthly predictions:")
print(predictions_df.round(2).to_string(index=False))

print("\nSaved:")
print(REPORT_DIR / "backtest_results.csv")
print(REPORT_DIR / "backtest_monthly_predictions.csv")
