
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression


def seasonal_trend_forecast(
    series,
    periods=6,
    window=36,
    seasonal_strength=0.5
):
    """
    Forecast using:
    - Linear trend from the latest 36 observations
    - Monthly seasonal adjustment
    - Half-strength seasonality

    Returns forecast values and estimated residuals.
    """

    series = series.dropna().astype(float)

    if len(series) < window:
        raise ValueError(
            f"Need at least {window} observations."
        )

    # Use only the most recent 36 months
    train = series.iloc[-window:]

    # Time index
    x = np.arange(len(train)).reshape(-1, 1)
    y = train.values

    # Fit linear trend
    model = LinearRegression()
    model.fit(x, y)

    fitted_trend = model.predict(x)

    # Residuals after removing trend
    residuals = y - fitted_trend

    # Calculate average seasonal residual by calendar month
    months = train.index.month

    seasonal_effects = (
        pd.DataFrame({
            "month": months,
            "residual": residuals
        })
        .groupby("month")["residual"]
        .mean()
    )

    # Future time index
    future_x = np.arange(
        len(train),
        len(train) + periods
    ).reshape(-1, 1)

    future_trend = model.predict(future_x)

    # Future calendar months
    future_dates = pd.date_range(
        start=train.index[-1] + pd.offsets.MonthBegin(1),
        periods=periods,
        freq="MS"
    )

    # Apply half-strength seasonal effect
    future_seasonality = np.array([
        seasonal_effects.get(date.month, 0.0)
        for date in future_dates
    ])

    forecast = (
        future_trend
        + seasonal_strength * future_seasonality
    )

    # Residuals for uncertainty estimation
    residual_std = np.std(
        residuals,
        ddof=1
    )

    result = pd.DataFrame({
        "forecast": forecast,
        "residual_std": residual_std
    }, index=future_dates)

    return result


def calculate_metrics(actual, predicted):
    """
    Calculate MAE and RMSE.
    """

    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)

    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return {
        "MAE": mae,
        "RMSE": rmse
    }
