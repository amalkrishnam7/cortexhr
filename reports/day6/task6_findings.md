# Task 6: Payroll Anomaly Detector

## 1. Objective

The objective was to identify unusual payroll records using
engineered ratio features, rule-based checks, and an Isolation
Forest model. The detector was evaluated against the provided
validation labels for all eight payroll error types.

## 2. Payroll Features

The following six ratio features were created:

1. **gross_vs_fixed**: Gross pay divided by monthly fixed gross.
   This helps identify unusual differences between gross pay
   and the employee's fixed salary.

2. **ded_ratio**: Total deductions divided by gross pay.
   This helps identify unusually high or low deduction proportions.

3. **net_ratio**: Net pay divided by gross pay.
   This helps identify unusual relationships between take-home
   pay and gross pay.

4. **overtime_ratio**: Overtime pay divided by gross pay.
   This helps identify unusually large overtime payments.

5. **variable_ratio**: Variable pay divided by gross pay.
   This helps identify unusual variable-pay proportions.

6. **lop_ratio**: Loss-of-pay days divided by payable days.
   This helps identify unusual proportions of unpaid days.

Zero denominators were handled by replacing the resulting
undefined ratios with missing values. Missing ratio values were
imputed using the median before fitting the model.

## 3. Detection Methods

### Rule-based checks

Two rule checks were implemented:

- Duplicate-payment rule: identifies multiple payroll records
  for the same employee and payroll run.
- Invalid-net-pay rule: identifies records where net pay is
  zero or negative.

Duplicate records are treated as potential anomalies and should
be reviewed against the payroll business rules before confirming
that an error occurred.

### Isolation Forest

An Isolation Forest model was trained on the six engineered
ratio features, using 200 trees and a contamination setting
of 3%. The validation labels were used for evaluation only;
they were not used to train the model.

### Combined detector

The final anomaly flag is true when the Isolation Forest flags
a record or either of the two rule checks flags it.

## 4. Overall Evaluation Results

The detector was evaluated against the 100 injected anomaly
records in the validation file.

| Detector | Precision | Recall | Total flagged |
|---|---:|---:|---:|
| Isolation Forest only | 0.100 | 0.220 | 221 |
| Combined model and rules | 0.164 | 0.420 | 256 |

The combined detector caught 42 of the 100 injected anomalies,
compared with 22 caught by the model alone. Combining rules
with the model improved recall from 22% to 42% and precision
from 10.0% to 16.4% in this evaluation.

These results indicate that the rules helped identify some
anomalies missed by the model, although the detector still
produced many flags that require investigation.

Precision should be interpreted cautiously because it depends
on whether records without validation labels are known to be
clean or simply unlabeled.

## 5. Results by Error Type

The combined detector produced the following results:

| Error type | Injected | Caught | Missed |
|---|---:|---:|---:|
| DOUBLE_PAYMENT | 15 | 15 | 0 |
| MISSED_DEDUCTION | 15 | 1 | 14 |
| NEGATIVE_NET | 8 | 8 | 0 |
| OVERTIME_SPIKE | 15 | 12 | 3 |
| ROLE_MISMATCH | 15 | 0 | 15 |
| STALE_SALARY | 12 | 0 | 12 |
| WRONG_DECIMAL | 15 | 1 | 14 |
| ZERO_PAY | 5 | 5 | 0 |
| **Total** | **100** | **42** | **58** |

The combined detector performed best on NEGATIVE_NET, ZERO_PAY,
and DOUBLE_PAYMENT, and also detected most OVERTIME_SPIKE cases.

MISSED_DEDUCTION and WRONG_DECIMAL were rarely detected.
ROLE_MISMATCH and STALE_SALARY were not detected in the
injected validation cases.

## 6. What Did the Rules Catch That the Model Missed?

The rule checks identified records that the Isolation Forest
did not flag. The notebook saved these records in
`payroll_rule_only_examples.csv`.

The combined detector caught more injected anomalies than
the model alone, showing that explicit business rules can
complement statistical anomaly detection.

Duplicate-payment rules can identify repeated records even when
their ratio features appear normal. The zero/negative net-pay
rule can also identify clearly invalid payment amounts that
may not always be detected by a model trained on ratios.

Every rule-only flag should be reviewed before it is classified
as a confirmed payroll error.

## 7. Which Error Type Is Hardest to Catch, and Why Would a
Person Find It Easy?

ROLE_MISMATCH and STALE_SALARY were the hardest error types
for this detector. The combined detector caught none of the
injected cases for either type.

### ROLE_MISMATCH

A salary can look numerically reasonable while being incorrect
for an employee's role or job level. The current ratio features
do not directly verify whether the salary matches the approved
salary range for that role.

A payroll reviewer could compare the employee's role and level
with the company's approved salary structure to identify the
mismatch.

### STALE_SALARY

A salary can look normal in isolation but may not reflect a
recent salary increment or approved revision. The current
features do not directly compare the payslip with the latest
approved salary record or salary history.

A payroll reviewer could compare the current payment with the
employee's latest approved salary and effective revision date.

These errors require business context and historical information,
not only unusual numerical ratios. Adding role-based salary
checks and comparisons with approved salary history could
improve detection.

## 8. Limitations and Improvements

- Review potential duplicate payments against payroll rules.
- Add role- and job-level salary validation.
- Compare current fixed salary with approved salary history.
- Improve detection of missed deductions and decimal errors
  using explicit business rules and expected-value checks.
- Review false positives before taking payroll action.
- Evaluate against confirmed clean and anomalous records where
  available.

## 9. Evidence Saved

The Task 6 evidence folder contains the following outputs:

- `payroll_anomaly_flags.csv`
- `payroll_overall_metrics.csv`
- `payroll_per_type_metrics.csv`
- `payroll_rule_only_examples.csv`
- `payroll_baseline_comparison.csv`
- `task6_findings.md`

The baseline comparison file should be created separately if
it has not already been saved.

## 10. Conclusion

A combined payroll anomaly detector was built using six ratio
features, an Isolation Forest model, and two rule-based checks.
In the validation evaluation, combining rules with the model
increased the number of injected anomalies caught from 22 to 42.
However, role mismatches, stale salaries, missed deductions, and
wrong-decimal errors remain important areas for improvement.
The results demonstrate why statistical models should be
combined with understandable payroll business rules.
