
# CortexHR — Attrition Model Evaluation
**Day 4: Metrics and Risk Bands**

## Overview

This evaluation examines a baseline Logistic Regression model designed to estimate employee attrition risk over the next 12 months. The objective is to help HR prioritize review by identifying groups of employees with relatively higher predicted attrition risk.

## Model Performance

The model achieved a ROC-AUC of **0.699** and a PR-AUC of **0.294**. Among the 239 employees classified in the High-risk band, 82 actually left within the 12-month period, giving a precision of 34.3%. The High-risk band captured 23.5% of all actual leavers (82 out of 349).

PR-AUC is particularly relevant for this dataset because attrition affects a minority of employees. It helps assess how effectively the model identifies leavers while accounting for false positives. The results indicate that the model can concentrate attrition cases within a smaller, prioritized group, although most actual leavers fall outside the High-risk band.

## Calibration and Risk Bands

The calibration curve lies mostly below the perfect-calibration line, indicating that predicted probabilities are generally higher than the observed attrition rates in the displayed groups. Therefore, the predicted probabilities should be interpreted with caution and not treated as precise individual-level estimates.

Employees were grouped according to their model scores:
- **High risk:** 239 employees (10.00%)
- **Medium risk:** 478 employees (20.01%)
- **Low risk:** 1,672 employees (69.99%)

The lift chart reports approximately 2.33× lift in the top 10% group compared with random selection of the same size. This indicates that the model's ranking concentrates more actual leavers in the highest-risk group than random selection would be expected to identify.

## Evaluation Summary

The baseline model provides a useful initial ranking of employees by estimated attrition risk. However, its calibration and ability to capture all actual leavers remain important considerations. The results support using the model as an aid to HR review, with individual cases assessed in their wider context. The scores should inform, rather than determine, HR decisions, and model performance should be monitored as additional data becomes available.
