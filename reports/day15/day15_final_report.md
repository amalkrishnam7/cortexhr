# Day 15 – Fair Pay Band Recommendation

## Objective
Develop a fair pay-band recommendation system using job-related
features and evaluate salary prediction accuracy and group gaps.

## Model Performance

| Model | MAE | R2 |
|---|---:|---:|
| Role Average Baseline | 115094.24 | 0.93 |
| Linear Regression | 113973.94 | 0.94 |
| Gradient Boosting | 57536.01 | 0.98 |

Gradient Boosting achieved the best test performance.

## Fairness Findings

### Gender
- Actual salary gap: Rs. 151,185.37
- Predicted salary gap: Rs. 163,423.30
- Difference: approximately Rs. 12,238.00

The Other group had only 8 test records, so its result requires
cautious interpretation.

### Career Gap
- Actual salary gap: Rs. 39,208.69
- Predicted salary gap: Rs. 70,711.04

Career-gap duration was excluded from model features. Differences
may remain through correlated job-related features.

## Mitigation Decisions

1. Gender was excluded from model features.
2. Career-gap duration was excluded from model features.
3. Approved salary-band limits were used for recommendations.
4. Group gaps were retained as HR review indicators.
5. No automatic group-based salary adjustments were applied.

## Salary Recommendation

The system generated 2,934 recommendations.

The recommended midpoint combines:
- 70% Gradient Boosting prediction
- 30% approved salary-band midpoint

The result is constrained within the approved salary range.

After blending:
- 2,243 predictions were naturally within the approved band.
- 691 predictions remained below the minimum before clipping.
- No predictions were above the maximum.
- 1,889 unique recommended midpoints were generated.


## Conclusion

The Gradient Boosting model outperformed the role-average baseline
and Linear Regression in the test evaluation.

A salary-band recommendation system was developed using job-related
features and approved salary boundaries. Gender and career-gap
duration were excluded from prediction features.

The fairness analysis identified group differences that require
further investigation. 


## Think for Yourself: If women in the data were paid less in the past, should the model copy that? What would you do?

No. If women were paid less than men in historical data, the model should not learn and reproduce that inequality in future salary recommendations.
Historical salary data may contain gender-based pay disparities. If we train a model directly on this data without considering fairness, it may continue recommending lower salaries to women, even when they have similar qualifications, experience, skills, and job responsibilities.

To reduce this risk, I made the following decisions:

- Excluded gender: Gender was not used as a model prediction feature.

- Excluded career gap: Career-gap duration was excluded from prediction features to avoid directly penalizing candidates for career breaks.

- Used job-related features: The model uses factors such as role, job level, prior experience, skills, work location, and market index.

- Used approved salary bands: Recommendations are constrained within the approved minimum and maximum salary limits.

- Measured fairness gaps: I compared actual and predicted salary differences across gender and career-gap groups using group_gap().

- Human review: Salary recommendations should be reviewed by HR rather than accepted automatically.