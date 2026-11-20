# Model Card: Payroll Anomaly Detection (CX-20)

## Purpose
Identify potentially anomalous payroll records using an unsupervised machine-learning model combined with rule-based checks, to assist payroll reviewers in prioritizing records for investigation.

**Not for:** Automatically accusing employees of misconduct, making disciplinary decisions, withholding salaries, or making final payroll decisions without human verification.

## Data

**Source:** `03_Data/csv/payroll_monthly_features.csv`

- **Records:** 7,355 payroll records
- **Columns:** 23
- **Date range:** April 2025 – September 2026
- **Period covered:** 18 months
- **Date column:** `month`

**Features used by the model:**
- `gross_vs_fixed`
- `ded_ratio`
- `net_ratio`
- `overtime_ratio`
- `variable_ratio`
- `lop_ratio`

These features are engineered from payroll amounts and attendance/payable-day information.

**Feature engineering:**
- `gross_vs_fixed` = gross pay / monthly fixed gross
- `ded_ratio` = total deductions / gross pay
- `net_ratio` = net pay / gross pay
- `overtime_ratio` = overtime pay / gross pay
- `variable_ratio` = variable pay / gross pay
- `lop_ratio` = LOP days / payable days

Division-by-zero results are converted to missing values. Infinite values are converted to missing values and handled using median imputation.

**Data removal:** Infinite values are converted to missing values before imputation.

## Method

**Algorithm:** Isolation Forest

**Configuration:**
- Estimators: 200
- Contamination: 0.03
- Random state: 42
- Parallel processing: `n_jobs=-1`
- Imputation: Median using `SimpleImputer`

The system combines model flags with additional rules:
- Duplicate payroll detection using employee ID and run ID
- Zero or negative net-pay detection

The combined anomaly flag is true when the model or either rule flags the record.

## Metrics

Evaluation was performed against 100 injected anomalies.

| Detector | Precision | Recall | Records flagged | Injected anomalies |
|---|---:|---:|---:|---:|
| Model-only Isolation Forest | 9.95% | 22.00% | 221 | 100 |
| Combined model + rules | 16.41% | 42.00% | 256 | 100 |
| Baseline Isolation Forest | 21.70% | 40.00% | 184 | 100 |

The combined detector improves recall over the baseline by 2 percentage points, but its precision is lower by approximately 5.29 percentage points. It flags more records, improving anomaly coverage while increasing review workload and false positives.


### Performance by anomaly type (combined detector)

| Anomaly type | Recall | Caught | Missed |
|---|---:|---:|---:|
| Double payment | 100% | 15 | 0 |
| Missed deduction | 6.67% | 1 | 14 |
| Negative net | 100% | 8 | 0 |
| Overtime spike | 80% | 12 | 3 |
| Role mismatch | 0% | 0 | 15 |
| Stale salary | 0% | 0 | 12 |
| Wrong decimal | 6.67% | 1 | 14 |
| Zero pay | 100% | 5 | 0 |

## Explanations

The detector uses engineered payroll ratios to identify records that differ from expected payroll patterns.

Rule-based reason codes include:
- `DUPLICATE_PAYMENT`
- `ZERO_OR_NEGATIVE_NET`
- `HIGH_OVERTIME_RATIO`
- `HIGH_DEDUCTION_RATIO`
- `GROSS_FIXED_MISMATCH`
- `LOW_NET_PAY_RATIO`
- `PAYROLL_MODEL_OUTLIER`

### Worked example

If the same employee and payroll run appear in multiple records, the duplicate-payment rule can flag those records even when the Isolation Forest model does not identify them as unusual.

The reason code indicates a condition requiring verification; it does not establish that an incorrect payment occurred.

## Fairness

No formal fairness evaluation across demographic or protected groups is documented in the verified evidence.

The system should not be used to make employee-level disciplinary, employment, or compensation decisions. Payroll reviewers must investigate flags using appropriate payroll documentation and organizational policies.

## Limits & risks

- The model has low precision and can produce many false positives.
- Missed-deduction and wrong-decimal anomalies have very low recall.
- Role mismatch and stale salary anomalies were not detected in the validation set.
- The model relies on engineered ratios and may not detect anomalies that require role, salary-history, or contextual information.
- The evaluation uses injected anomalies; real-world anomaly distributions may differ.
- A flagged record is not proof of fraud, financial loss, or employee wrongdoing.
- The rule-only and model-based signals can require substantial human review.

**Drift signs to watch:**
- Increasing flag rates
- Changes in payroll distributions or deduction patterns
- Increasing false-positive rates during reviewer feedback
- Changes in payroll structure, salary policy, or feature definitions
- Degradation in detection of known anomaly types

## Version & owner

- **Model version:** `payroll-v1`
- **Algorithm:** Isolation Forest
- **Artifact:** `models/payroll_detector.joblib`
- **Date:** 20 November 2026
- **Owner:** Amal Krishna M.
