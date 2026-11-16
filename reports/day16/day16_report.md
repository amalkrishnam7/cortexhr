
# Task 16 – Forecast the Future: Headcount with Uncertainty

## 1. Objective

The objective was to forecast company headcount and employee exits for six months, provide an 80% prediction interval, handle workforce events and evaluate forecasting performance using historical backtesting.

## 2. Historical Data Analysis

The monthly headcount dataset contains 81 months of company-wide records from January 2020 to September 2026.

- Company headcount increased from 171 employees in January 2020 to 441 in September 2026.
- Strong growth occurred during 2022–2024.
- Growth slowed during parts of 2025 and increased again in 2026.
- Monthly exits fluctuated between 0 and 10.
- October 2025 recorded the highest exits, with 10 employees leaving.
- No missing months, missing values or duplicate company-wide monthly records were found.

Monthly averages showed differences in hiring and exits, but a consistent repeating annual seasonal pattern was not established.

## 3. Workforce Events

Nine workforce events were inspected, including:

- COVID-19 hiring freeze (April–June 2020).
- Reduced increment cycle (April 2021).
- Support scale-up (September–November 2022).
- Engineering hiring drive (July–August 2023).
- Sales expansion (January–February 2024).
- Data & AI team build-out (January–June 2025).
- Appraisal framework and performance bonus changes.

Event indicators were included as explanatory variables in the SARIMAX backtest model. The final selected seasonal baseline does not explicitly estimate event effects. No future events were supplied, so the six-month forecast assumes no new planned workforce events.

## 4. Forecasting Methods

Two methods were evaluated.

### Seasonal Trend Baseline

- Used the most recent 36 months.
- Fitted a linear trend.
- Calculated monthly seasonal deviations.
- Applied half-strength seasonality.

### SARIMAX with Workforce Events

- Used SARIMAX with order (1,1,1).
- Used seasonal order (1,0,0,12).
- Included historical hiring-event and policy-event indicators.

## 5. Backtesting Results

The last six known months, April–September 2026, were hidden during training and used for testing.

| Metric | Method | MAE | RMSE |
|---|---|---:|---:|
| Headcount | Seasonal baseline | 8.212 | 8.754 |
| Headcount | SARIMAX with events | 8.043 | 10.615 |
| Exits | Seasonal baseline | 1.907 | 2.166 |
| Exits | SARIMAX with events | 1.931 | 2.334 |

The seasonal baseline achieved lower RMSE for headcount and lower MAE and RMSE for exits. It was selected for the first six-month forecast.

SARIMAX had a slightly lower headcount MAE, so the baseline is not better on every metric.

## 6. Six-Month Forecast

The selected model was trained through September 2026 and forecast:

- October 2026
- November 2026
- December 2026
- January 2027
- February 2027
- March 2027

The main forecast contains 72 rows:
- 66 headcount forecasts across 11 departments.
- 6 company-wide monthly attrition-rate forecasts.

A separate file contains 66 department-level exit forecasts.

The forecast includes lower and upper 80% uncertainty bounds.

The main output matches the 10 columns in sample_forecast.csv.

## 7. Validation Results

The final validation script passed all 13 checks.

- Output columns match the sample.
- Output row count matches the sample.
- Six forecast months are present.
- All required departments are included.
- Headcount and attrition metric counts are correct.
- No missing forecast values.
- Forecast IDs are unique.
- Prediction bounds contain forecast values.
- Forecasts are non-negative.
- Both backtesting methods and targets are present.
- Training cutoff is September 2026.

Checker result: 13/13 PASS.

## 8. Which Month Would I Trust Least?

I would trust March 2027 the least among the forecast months because it is the furthest month from the training period. Uncertainty generally increases with the forecast horizon, and unexpected workforce events could change the actual headcount or exits.

October 2025 is also an unusual historical month because it recorded 10 exits, the highest in the dataset.


## 9. Evidence Files

All evidence is stored under `reports/day16/`.

| Evidence | File |
|---|---|
| Historical trend chart | historical_trend.png |
| Historical monthly summary | monthly_history_summary.csv |
| Seasonality summary | monthly_seasonality_summary.csv |
| Workforce event analysis | event_impact_history.csv |
| Sample output schema | sample_forecast_schema.csv |
| Backtest metrics | backtest_results.csv |
| Monthly backtest predictions | backtest_monthly_predictions.csv |
| Six-month forecast | six_month_forecast.csv |
| Separate exit forecast | six_month_exits_forecast.csv |
| Forecast chart with 80% intervals | forecast_chart.png |
| Forecast metadata | forecast_metadata.json |
| Final validation results | forecast_validation.json |

## Conclusion

Task 16 produced a six-month workforce forecast using historical data, compared a seasonal baseline with SARIMAX, evaluated both through backtesting and generated forecast ranges. The final output passed all 13 validation checks and was saved for use in the next phase.
