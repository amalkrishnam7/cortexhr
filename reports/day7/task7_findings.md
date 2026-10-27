# Task 7 — Payroll Anomaly Reasons and Review

## Outputs
- Payroll anomaly results: `payroll_anomaly_results.csv`
- Review worksheet: `task7_friend_review.csv`

## Results
- Flagged payroll records: 256
- Output columns: 12
- Review rows prepared: 20
- Rows with feedback text: 0

## Reason-code distribution
reason_code
GROSS_FIXED_MISMATCH     150
PAYROLL_MODEL_OUTLIER     46
DUPLICATE_PAYMENT         30
ZERO_OR_NEGATIVE_NET      13
HIGH_OVERTIME_RATIO       13
HIGH_DEDUCTION_RATIO       4

## Ranking
Records are sorted by `money_at_risk` in descending order.
For gross-mismatch flags, the amount is a preliminary estimate
calculated as gross pay minus monthly fixed gross, floored at zero.
For zero or negative net-pay flags, absolute net pay is used as
a review-priority proxy. Other flags have no monetary estimate
until a defensible calculation is available. These values are
not confirmed financial losses.
