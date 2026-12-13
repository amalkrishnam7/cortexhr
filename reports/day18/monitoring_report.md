# CortexHR - Task 18 Monitoring Report

- **Overall PSI status:** ALERT
- **Checked at (UTC):** 2026-12-13T18:55:08.851085+00:00

## 1. PSI Results

                feature      psi status  reference_missing_pct  scoring_missing_pct  reference_rows  scoring_rows
months_since_last_raise 3.834631  ALERT                   0.00                 0.00            2389           430
     attendance_rate_3m 1.467049  ALERT                   0.00                 0.00            2389           430
          tenure_months 0.208619  WATCH                   0.00                 0.00            2389           430
   unpaid_leave_days_6m 0.150847  WATCH                   0.00                 0.00            2389           430
             comp_ratio 0.103822  WATCH                   0.00                 0.00            2389           430
  last_engagement_score 0.056933     OK                  22.10                16.98            2389           430
 total_experience_years 0.050952     OK                   0.00                 0.00            2389           430
last_performance_rating 0.033545     OK                   7.62                22.56            2389           430

## 2. Twin-Resume Fairness

- Pairs tested: 25
- Jobs compared: 10
- Total comparisons: 250
- Average score gap: 0.000000
- Maximum score gap: 0.000000

## 3. Pay-Gap Fairness

- Test records: 587
- Actual gender gap: ₹151,185.37
- Predicted gender gap: ₹163,423.30
- Actual career gap: ₹39,208.69
- Predicted career gap: ₹70,711.04

Fairness gaps are indicators for investigation, not proof of discrimination.

## 4. Four-Step ALERT Action Plan

1. Identify the features with PSI above 0.25 and verify the data pipeline.
2. Check for changes in employee populations, collection methods, and missing values.
3. Ask HR and model owners to review affected predictions and fairness results.
4. Document the investigation, consider retraining or recalibration, and rerun validation before release.