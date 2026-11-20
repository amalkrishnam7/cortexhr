# Model Card: Workforce Forecasting

## 1. Model Overview

**Model Name:** Workforce Forecasting  
**Model Version:** seasonal-trend-baseline-0.1  
**Model Type:** Statistical Time-Series Forecasting Baseline  
**Forecast Horizon:** 6 months  
**Training Window:** 36 months  
**Project:** CortexHR AI/ML Audit

The Workforce Forecasting model forecasts monthly employee headcount and employee exits using historical workforce data. It uses a linear trend combined with monthly seasonal adjustments to estimate future workforce patterns.

The model supports HR workforce planning, staffing analysis, and capacity planning.

---

## 2. Intended Use

### Intended Uses

- Forecast future workforce headcount.
- Estimate monthly employee exits.
- Support workforce capacity planning.
- Assist HR in identifying staffing trends.
- Support recruitment and workforce planning decisions.
- Provide forecast ranges to help understand uncertainty.

### Out-of-Scope Uses

- Making automatic hiring or termination decisions.
- Determining individual employee performance.
- Making employee-level employment decisions.
- Treating forecasts as guaranteed future outcomes.
- Making staffing decisions without considering business conditions.

The forecasts are advisory and must be interpreted by HR and management.

---

## 3. Dataset

### Historical Data

**Headcount History:**

`03_Data/csv/monthly_headcount_history.csv`

**Workforce Events:**

`03_Data/csv/workforce_events.csv`

**Sample Forecast Schema:**

`03_Data/csv/sample_forecast.csv`

The model uses historical monthly workforce information to generate forecasts.

The historical training cutoff was September 2026.

### Forecast Coverage

The model produces forecasts for:

- Company-wide workforce (`ALL`)
- Department D01
- Department D02
- Department D03
- Department D04
- Department D05
- Department D06
- Department D07
- Department D08
- Department D09
- Department D10

Each department must have at least 36 months of historical data.

---

## 4. Model Methodology

The forecasting methodology consists of:

1. Linear trend estimation using the latest 36 monthly observations.
2. Calculation of residuals after removing the trend.
3. Estimation of monthly seasonal effects from historical residuals.
4. Application of half-strength seasonal adjustment.
5. Generation of forecasts for six future months.
6. Calculation of approximate 80% prediction intervals.

### Trend Model

Linear Regression is fitted to the latest 36 observations.

The trend is represented as:

`Trend = a + b × time`

Where:

- `a` represents the intercept.
- `b` represents the estimated trend coefficient.
- `time` represents the sequential monthly index.

### Seasonality

Residuals are calculated after fitting the linear trend.

Monthly seasonal effects are calculated by averaging residuals belonging to the same calendar month.

The model applies seasonal adjustments at 50% strength.

### Final Forecast

The forecast is calculated as:

`Forecast = Linear Trend + 0.5 × Monthly Seasonal Effect`

The seasonal strength is set to `0.5`.

---

## 5. Model Configuration

| Parameter | Value |
|---|---|
| Model version | seasonal-trend-baseline-0.1 |
| Forecast method | Linear trend + half-strength seasonality |
| Training window | 36 months |
| Forecast horizon | 6 months |
| Seasonal strength | 0.5 |
| Confidence Z value | 1.281551565545 |
| Prediction interval | 80% |
| Training cutoff | September 2026 |
| Future events assumption | No known future events |

### Implementation

The forecasting algorithm uses:

- Python
- NumPy
- Pandas
- Scikit-learn
- LinearRegression

The forecasting function is implemented in:

`src/forecasting/forecast_utils.py`

The main forecasting script is:

`src/forecasting/forecast_future.py`

---

## 6. Forecast Uncertainty

The model estimates uncertainty using the standard deviation of historical residuals after trend removal.

The uncertainty increases with the forecast horizon.

The approximate prediction interval is calculated using:

`Uncertainty = Confidence Z × Residual Standard Deviation × Horizon Adjustment`

The forecast produces:

- `forecast_value`
- `lower_80`
- `upper_80`

The lower bound is constrained to non-negative values.

These intervals are approximate and represent model-estimated uncertainty rather than guaranteed ranges.

---

## 7. Forecast Outputs

### Forecast Metrics

The model generates forecasts for:

- `headcount_end`
- `exits`
- `attrition_rate_monthly_pct`

### Forecast Period

The six-month forecast period is:

- October 2026
- November 2026
- December 2026
- January 2027
- February 2027
- March 2027

### Department Coverage

Forecasts are generated for the company as a whole and for departments D01–D10.

### Output Files

Main workforce forecast:

`reports/day16/six_month_forecast.csv`

Employee exits forecast:

`reports/day16/six_month_exits_forecast.csv`

Forecast chart:

`reports/day16/forecast_chart.png`

Forecast metadata:

`reports/day16/forecast_metadata.json`

Forecast validation:

`reports/day16/forecast_validation.json`

---

## 8. Attrition Rate Calculation

The company-level monthly attrition rate is estimated using forecast employee exits divided by the starting headcount.

The calculation is:

`Monthly Attrition Rate (%) = Forecast Exits / Starting Headcount × 100`

The starting headcount for subsequent forecast months uses the previous month's forecast headcount.

This is a forecasted monthly rate and should not be interpreted as an annual attrition rate.

---

## 9. Validation Results

Forecast validation was performed against the expected sample schema and forecast requirements.

### Validation Summary

**Overall Status:** PASS

**Checks Passed:** 13 out of 13

| Validation | Result |
|---|---|
| Columns match sample schema | PASS |
| Row count matches sample | PASS |
| Six forecast months | PASS |
| Department coverage matches | PASS |
| Headcount rows present | PASS |
| Attrition rows present | PASS |
| No missing values | PASS |
| Unique forecast IDs | PASS |
| Valid 80% prediction intervals | PASS |
| Non-negative forecasts | PASS |
| Backtest includes both methods | PASS |
| Backtest includes both targets | PASS |
| Training cutoff September 2026 | PASS |

### Validation Interpretation

All 13 structural and consistency checks passed.

These checks confirm that the forecast outputs meet the expected schema, coverage, completeness, and interval requirements.

Passing structural validation does not independently establish forecasting accuracy. Forecast accuracy should also be assessed using backtesting metrics such as MAE and RMSE against historical actual values.

---

## 10. Limitations and Risks

- The model is a relatively simple trend-and-seasonality baseline.
- It assumes historical workforce patterns remain informative about the future.
- Sudden organizational changes may not be captured.
- Hiring freezes, restructuring, acquisitions, layoffs, or business expansions can affect accuracy.
- Future workforce events are assumed to be unknown.
- The model may not capture complex nonlinear workforce behavior.
- Forecast uncertainty may be underestimated during major organizational changes.
- Department-level forecasts may be less reliable when historical data is limited.
- Forecasts should not be interpreted as guaranteed future employee counts.
- Validation PASS indicates structural validity, not necessarily predictive accuracy.

---

## 11. Human Oversight

The model is intended to assist HR and management with workforce planning.

Human reviewers should:

- Review forecast trends and prediction intervals.
- Consider upcoming recruitment plans.
- Account for known organizational changes.
- Review planned restructuring or business expansion.
- Evaluate forecast assumptions.
- Compare forecasts against actual workforce data.
- Avoid using forecasts as the sole basis for staffing decisions.

Final workforce planning decisions remain with authorized human decision-makers.

---

## 12. Monitoring and Future Improvements

Recommended future improvements:

- Perform regular backtesting.
- Monitor MAE and RMSE.
- Compare forecasted headcount against actual headcount.
- Compare forecasted exits against actual exits.
- Reassess seasonal strength.
- Incorporate known future workforce events.
- Improve handling of department-level data.
- Evaluate alternative forecasting methods.
- Monitor forecast errors over time.
- Retrain or update the model as new historical data becomes available.

---

## 13. Artifacts

**Main Forecast:**

`reports/day16/six_month_forecast.csv`

**Employee Exits Forecast:**

`reports/day16/six_month_exits_forecast.csv`

**Forecast Visualization:**

`reports/day16/forecast_chart.png`

**Metadata:**

`reports/day16/forecast_metadata.json`

**Validation:**

`reports/day16/forecast_validation.json`

**Implementation:**

- `src/forecasting/forecast_future.py`
- `src/forecasting/forecast_utils.py`
- `src/forecasting/validate_forecast.py`

---

## 14. Conclusion

The Workforce Forecasting model provides a six-month workforce outlook using a 36-month linear trend and half-strength monthly seasonality.

It generates forecasts for headcount, employee exits, and monthly company attrition rate, along with approximate 80% prediction intervals.

All 13 forecast validation checks passed. However, structural validation does not guarantee predictive accuracy. The model should be used as a workforce planning aid, with forecasts reviewed alongside business conditions, known workforce events, historical accuracy, and human judgment.

The model should remain advisory and should not be used for automatic employment decisions.
