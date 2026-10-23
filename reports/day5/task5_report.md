# Task 5: Attendance Anomaly Detection

## 1. Objective

The objective was to detect unusual monthly attendance records using unsupervised learning and simple attendance rules, then evaluate the detector using hidden validation labels.

## 2. Methodology

The attendance dataset contained 7,339 records and 16 columns. Eleven numeric features describing scheduled and present days, work-from-home days, paid and unpaid absences, absence streaks, late arrivals, working hours, overtime, and attendance rate were selected.

An Isolation Forest model was trained without anomaly labels using `contamination=0.03`, `n_estimators=200`, and `random_state=42`. The model flagged 221 records, approximately 3.01% of the dataset.

Two rules were added: zero recorded attendance despite scheduled working days, and an unpaid absence streak of at least five days. Combining the model and rules flagged 223 unique records (3.04%).

## 3. Validation Results

The combined detector was evaluated against the 150 records in the hidden attendance anomaly validation file using the project's `catch_rate()` helper.

- Records flagged: 223
- Known anomalies: 150
- Known anomalies caught: 88
- Precision: 0.3946 (39.46%)
- Recall: 0.5867 (58.67%)
- Known anomalies missed: 62

Precision measures the proportion of flagged records that were known anomalies. Recall measures the proportion of known anomalies detected.

## 4. Baseline Comparison

The supplied attendance baseline reported precision of 0.403 and recall of 0.593. The combined detector achieved precision of 0.3946 and recall of 0.5867, slightly below the baseline on both metrics.

The detector therefore performed close to the reference baseline but did not exceed it. These results provide a measured assessment rather than an assumption that the model is better.

## 5. Missed Anomalies

The detector missed 62 of the 150 known anomalies. The missed cases were distributed across two anomaly types:

| Anomaly Type | Missed Count |
|---|---:|
| IMPOSSIBLE_HOURS | 35 |
| LATE_SPIKE | 27 |
| **Total** | **62** |

**IMPOSSIBLE_HOURS** was the most frequently missed type, accounting for 35 of the 62 missed anomalies (56.45%). These cases may be difficult to detect when unusual working-hour values do not form a sufficiently isolated pattern across the selected features.

**LATE_SPIKE** accounted for the remaining 27 missed anomalies (43.55%). A sudden increase in late arrivals may be difficult to identify when the model considers monthly attendance features without information about an employee's normal historical pattern.

A possible improvement is to add explicit data-quality checks for impossible working-hour values and evaluate a rule for unusually high late arrivals. These changes should be tested separately against the validation labels and compared with the existing baseline before adoption.

## 6. Limitations and Review Prioritization

Isolation Forest identifies unusual combinations of numeric features but does not know whether a flagged record represents a genuine problem. The simple rules capture zero attendance and long unpaid absence streaks, but other anomaly patterns may remain undetected.

The review-priority score combines the model flag and the two rule flags. It is a prioritization aid, not a probability of wrongdoing. HR should review flagged records in context and verify attendance data before taking action.

## 7. Conclusion

An unsupervised attendance anomaly detector was built using Isolation Forest and two simple rules. It flagged 223 records and detected 88 of the 150 known anomalies, achieving precision of 39.46% and recall of 58.67%. The detector was trained without hidden labels, and the labels were used only for evaluation.
