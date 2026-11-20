# Attendance Anomaly Detection — Model Card

## Model Information

- **Model Name:** Attendance Anomaly Detection
- **Model Version:** attendance-v1
- **Model Type:** Hybrid anomaly detection system
- **Algorithms:** Isolation Forest and rule-based detection
- **Project:** CortexHR
- **Model Artifact:** `models/attendance_detector.joblib`
- **Status:** Experimental — requires human review
- **Model Owner:** Amal Krishna M.
- **Documentation Date:** November 20, 2026

---

## 1. Model Overview

The Attendance Anomaly Detection system identifies potentially unusual attendance patterns in monthly employee attendance records.

The system combines an unsupervised machine learning model, Isolation Forest, with two predefined attendance rules.

The objective is to help HR reviewers identify attendance records that may require further investigation. The system is not designed to determine misconduct or make disciplinary decisions.

---

## 2. Intended Use

### Intended Uses

- Identifying potentially unusual monthly attendance patterns.
- Highlighting attendance records for HR review.
- Detecting unusual combinations of attendance and working-hour features.
- Supporting attendance data quality checks.
- Prioritizing records for further investigation.

### Out-of-Scope Uses

The model must not be used independently to:

- Accuse an employee of misconduct.
- Make disciplinary decisions.
- Automatically penalize employees.
- Reduce salary or benefits.
- Make employment termination decisions.
- Determine employee performance.
- Treat anomaly flags as proof of attendance violations.

All flagged records require human verification and contextual review.

---

## 3. Dataset

### Training Dataset

- **File:** `03_Data/csv/attendance_monthly_features.csv`
- **Records:** 7,339
- **Features:** 16 columns
- **Period:** April 2025 – September 2026

### Dataset Fields

- `attendance_feature_id`
- `employee_id`
- `month`
- `department_id`
- `job_level`
- `scheduled_days`
- `present_days`
- `wfh_days`
- `half_days_unpaid`
- `paid_leave_days`
- `unpaid_absence_days`
- `longest_unpaid_streak_days`
- `late_arrivals`
- `avg_hours_worked`
- `overtime_hours`
- `attendance_rate`

### Missing Data

The attendance dataset was inspected, and no missing values were found in the 16 columns.

The model pipeline nevertheless includes median imputation as a preprocessing step.

---

## 4. Features Used by the Model

The Isolation Forest model uses the following 11 numeric features:

- `scheduled_days`
- `present_days`
- `wfh_days`
- `half_days_unpaid`
- `paid_leave_days`
- `unpaid_absence_days`
- `longest_unpaid_streak_days`
- `late_arrivals`
- `avg_hours_worked`
- `overtime_hours`
- `attendance_rate`

Identifiers, month, department, and other categorical fields are not included in the Isolation Forest feature matrix.

---

## 5. Model Architecture and Methodology

### Isolation Forest

Isolation Forest is an unsupervised anomaly detection algorithm that identifies observations that are relatively easy to isolate from the rest of the dataset.

Records identified as anomalies by the model receive an anomaly flag.

### Model Parameters

| Parameter | Value |
|---|---|
| Algorithm | Isolation Forest |
| Number of estimators | 200 |
| Contamination | 0.03 |
| Random state | 42 |
| Number of jobs | -1 |
| Imputation strategy | Median |

The model is trained on the attendance feature matrix after median imputation.

Prediction values:

- `-1` — Anomaly
- `1` — Normal

---

## 6. Rule-Based Detection

Two additional rules are applied alongside Isolation Forest.

### Rule 1: Zero Attendance

A record is flagged when:

- `scheduled_days > 0`
- `present_days == 0`

### Rule 2: Long Unpaid Absence Streak

A record is flagged when:

- `longest_unpaid_streak_days >= 5`

### Combined Detection Logic

A record is flagged when the Isolation Forest model or either rule identifies it as an anomaly.

The combined detector therefore uses:

- Isolation Forest anomaly flag
- Zero-attendance rule
- Long-absence rule

The final anomaly flag is the logical OR of these three signals.

---

## 7. Review Prioritization

The system calculates a review-priority score by adding the number of detection signals triggered:

- Isolation Forest flag
- Zero-attendance rule
- Long-absence rule

### Review Priority Labels

- **High:** Two or more detection signals triggered.
- **Review:** One detection signal triggered.
- **Not flagged:** No detection signal triggered.

These labels indicate detection strength only. They do not represent employee risk, misconduct, or confirmed violations.

---

## 8. Evaluation

The model was evaluated using a separate validation-label file.

**Validation file:**

`04_Validation_Vault/unlock_CX-05_attendance_anomaly_labels.csv`

### Hybrid Detector Results

| Metric | Value |
|---|---:|
| Total attendance records | 7,339 |
| Actual anomalies | 150 |
| Records flagged | 223 |
| Anomalies detected | 88 |
| Anomalies missed | 62 |
| Precision | 39.46% |
| Recall | 58.67% |

### Baseline Comparison

| Metric | Isolation Forest + Rules | Provided Baseline |
|---|---:|---:|
| Records flagged | 223 | 221 |
| Precision | 39.46% | 40.30% |
| Recall | 58.67% | 59.30% |

The hybrid detector performed slightly below the supplied baseline in this evaluation.

The results indicate that the model can identify a portion of the injected attendance anomalies, but it also produces false positives and misses genuine anomalies.

ROC-AUC and PR-AUC were not reported for this model.

---

## 9. Missed Anomaly Analysis

The 62 missed anomalies consisted of:

| Anomaly Type | Missed Count |
|---|---:|
| IMPOSSIBLE_HOURS | 35 |
| LATE_SPIKE | 27 |
| **Total** | **62** |

The largest missed category was `IMPOSSIBLE_HOURS`, followed by `LATE_SPIKE`.

This indicates that the current detection approach may need additional specialized rules or improved feature handling to detect these anomaly types more effectively.

---

## 10. Limitations

- The model is unsupervised and does not directly learn from confirmed attendance violations.
- The detector produces false positives.
- The detector misses some injected anomalies.
- Performance is slightly below the provided baseline.
- The contamination parameter influences the expected anomaly proportion.
- Anomalies represent unusual patterns, not necessarily errors or misconduct.
- Attendance patterns may vary across departments, roles, schedules, and work arrangements.
- The evaluation is based on the provided validation labels and may not represent real-world performance.
- The model has not been demonstrated to generalize to future attendance data.
- No quantitative subgroup fairness evaluation has been documented.

---

## 11. Fairness and Responsible Use

Attendance anomalies must not automatically be interpreted as employee misconduct.

Differences in attendance patterns may arise from:

- Approved leave.
- Flexible work arrangements.
- Work-from-home policies.
- Different shift schedules.
- Department-specific requirements.
- Data recording errors.
- Disability-related or other approved accommodations.

Human reviewers must verify attendance records, schedule context, policy requirements, and available explanations before taking action.

The model must not be used as the sole basis for employee discipline, compensation changes, or employment decisions.

---

## 12. Human Oversight

Every flagged attendance record requires human review.

Reviewers should:

1. Verify the underlying attendance data.
2. Confirm the employee's scheduled working days.
3. Check approved leave and work arrangements.
4. Review the specific detection signals.
5. Identify possible data-quality issues.
6. Document the review outcome.

The model should support HR review, not replace human judgment.

---

## 13. Artifacts and Outputs

### Model Artifact

`models/attendance_detector.joblib`

The saved artifact contains:

- Isolation Forest model.
- Median imputer.
- Feature-column list.
- Model version.

### Generated Reports

- `reports/day5/attendance_anomaly_flags.csv`
- `reports/day5/missed_anomaly_types.csv`
- `reports/day5/anomaly_metrics.csv`

---

## 14. Versioning

- **Version:** attendance-v1
- **Algorithm:** Isolation Forest + rule-based detection
- **Model artifact:** `attendance_detector.joblib`
- **Status:** Experimental
- **Deployment status:** Requires human review before operational use

---

## Conclusion

Attendance Anomaly Detection provides a hybrid approach for identifying potentially unusual attendance patterns using Isolation Forest and predefined attendance rules.

Although it detects some injected anomalies, its performance is slightly below the provided baseline, and a considerable number of anomalies remain undetected.

The system should therefore remain an HR review-support tool and should not be used for automated or punitive employment decisions.
