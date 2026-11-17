from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[4]


class ForecastService:
    def __init__(self):
        forecast_file = (
            PROJECT_ROOT / "reports/day16/six_month_forecast.csv"
        )

        metadata_file = (
            PROJECT_ROOT / "reports/day16/forecast_metadata.json"
        )

        if not forecast_file.exists():
            raise FileNotFoundError(
                f"Forecast file not found: {forecast_file}"
            )

        if not metadata_file.exists():
            raise FileNotFoundError(
                f"Forecast metadata not found: {metadata_file}"
            )

        self.forecasts = pd.read_csv(forecast_file)
        self.metadata = pd.read_json(metadata_file, typ="series").to_dict()

        required_columns = {
            "forecast_id",
            "metric",
            "department_id",
            "forecast_month",
            "forecast_value",
            "lower_80",
            "upper_80",
            "method",
            "trained_through",
            "model_version",
        }

        if not required_columns.issubset(self.forecasts.columns):
            raise ValueError("Forecast CSV is missing required columns.")

        if self.forecasts.empty:
            raise ValueError("Forecast dataset is empty.")

    def get_forecasts(
        self,
        metric=None,
        department_id=None,
    ):
        data = self.forecasts.copy()

        if metric:
            data = data[
                data["metric"].astype(str) == metric
            ]

        if department_id:
            data = data[
                data["department_id"].astype(str) == department_id
            ]

        if data.empty:
            return []

        return data.to_dict(orient="records")