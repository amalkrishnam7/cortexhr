# Day 14 – Employee Attrition Risk Scoring and Explainability

## 1. Objective

Score all 430 active employees using the trained Attrition Model v2, assign risk bands, and generate three human-readable SHAP explanations for each employee.

The output is intended to support HR review and employee-support planning. It must not be used as an automated employment decision.

## 2. Model and data

- Model version: attrition-v2
- Model: XGBoost pipeline
- Scoring dataset: attrition_scoring_2026.csv
- Employees scored: 430
- Original model features: 31
- Transformed features used for SHAP: 131
- SHAP explanation method: TreeExplainer
- Risk score: predicted probability for the 12-month attrition target

## 3. Risk band distribution

| Risk band | Employees | Percentage |
|---|---:|---:|
| High | 43 | 10% |
| Medium | 86 | 20% |
| Low | 301 | 70% |
| Total | 430 | 100% |

Risk bands use the company's risk_bands() helper:
- High: top 10% of scores
- Medium: next 20%
- Low: remaining scores

These are relative cohort-based bands, not independently validated thresholds.

## 4. Explainability approach

SHAP values were calculated for all 430 employees.

Encoded feature contributions were aggregated to their original feature names. The three strongest eligible absolute SHAP contributions were selected for each employee.

Potentially sensitive or proxy fields were excluded from the displayed individual explanations:
- highest_education
- department_id
- role_id
- job_level
- work_location
- work_mode
- employment_type

These exclusions affect displayed explanations only. They do not remove these features from the trained model.

## 5. Explanation wording

Individual explanations show:
- The recorded feature and its value, where applicable.
- Whether the feature contributed to a higher or lower model score.
- Neutral language that avoids claiming causation.

A SHAP contribution describes model behaviour. It does not establish why an employee may leave.

## 6. Manual wording review

Ten sample employee records were inspected.

Review findings:
- Tenure wording was kept neutral and does not characterize new joiners as a problem.
- Engagement wording describes a model contribution rather than assigning personal fault.
- Commute wording reports the recorded distance without assuming the employee can change it.
- Education and other selected proxy fields are excluded from individual explanations.


## 7. Validation results

| Validation | Result |
|---|---:|
| Total output rows | 430 |
| Unique employee IDs | 430 |
| Missing reason fields | 0 |
| Missing risk scores | 0 |
| Missing risk bands | 0 |
| Missing human-review notes | 0 |
| Output columns | 11 |

The output schema matches sample_attrition_risk.csv.

## 8. Evidence files

All evidence is saved in reports/day14:

1. attrition_risk_explanations.csv
2. sample_10_rows.csv
3. shap_summary.png
4. shap_top_drivers.csv
5. wording_review.csv
6. day14_explanation_report.md

## 9. Conclusion

The Day 14 pipeline successfully generated risk scores, risk bands, and three SHAP-based explanations for all 430 active employees.

All output validation checks passed. Ten sample records were reviewed for explanation clarity, and the wording review evidence was updated.

