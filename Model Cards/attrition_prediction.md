# Model Card: Attrition Prediction Model (v2)

## 1. Model Overview

- **Model Name:** CortexHR Attrition Prediction Model
- **Version:** attrition-v2
- **Model Type:** Supervised Machine Learning Classification
- **Algorithm:** XGBoost Classifier
- **Owner:** Amal Krishna M.
- **Last Updated:** 20 November 2026

### Purpose

The model predicts the likelihood that an employee will leave the organization within the next 12 months. It is designed to help HR teams identify potential retention risks and prioritize supportive interventions.

The model is intended to support HR decision-making and must not be used as the sole basis for employment-related decisions.

---

## 2. Dataset

- **Dataset:** `03_Data/csv/attrition_dataset.csv`
- **Total Records:** 2,389
- **Total Columns:** 42
- **Observation Period:** January 2021 – September 2025
- **Target Variable:** `left_within_12m`
- **Additional Target:** `voluntary_left_within_12m`

### Target Distribution

- Employees who left: 349
- Employees who stayed: 2,040
- Attrition rate: 14.61%

### Data Sources

The dataset contains data from:

- Historical employee records
- Employee master snapshot data

Source distribution:
- `historical_extension`: 2,000 records
- `master_employee_snapshot`: 389 records

### Missing Data

Missing values were identified in several columns, including:

- `resignation_date`
- `exit_reason`
- `exit_date`
- `exit_interview_done`
- `fnf_settlement_amount`
- `months_since_last_promotion`
- `last_engagement_score`
- `last_raise_pct`
- `last_performance_rating`
- `commute_distance_km`

Missing values are handled using preprocessing pipelines rather than manually replacing them with fixed values.

---

## 3. Features and Preprocessing

The model uses 31 predictive features from employee, job, compensation, performance, engagement, attendance, and work-pattern information.

### Numerical Features

- Job level
- Tenure
- Total experience
- Previous employers
- Commute distance
- Annual fixed pay
- Compensation ratio
- Raises received
- Last raise percentage
- Months since last raise
- Promotions received
- Months since last promotion
- Internal transfers
- Last performance rating
- Last engagement score
- Manager changes in the last 12 months
- Training hours in the last 12 months
- Attendance rate in the last 3 months
- Late arrivals in the last 3 months
- Average overtime hours per month
- Average hours worked
- Work-from-home share
- Unpaid leave days
- Paid leave days
- Prior departmental attrition rate

### Categorical Features

- Department ID
- Role ID
- Work location
- Work mode
- Employment type
- Highest education

### Preprocessing

The preprocessing pipeline includes:

- Median imputation for numerical features
- Standard scaling for numerical features
- Most-frequent-value imputation for categorical features
- One-hot encoding for categorical variables
- Handling unknown categorical values using `handle_unknown="ignore"`

Exit-related fields and target-related information are excluded from model inputs to reduce data leakage.

---

## 4. Model Methodology

### Algorithm

XGBoost Classifier.

### Configuration

- `n_estimators`: 250
- `max_depth`: 2
- `learning_rate`: 0.03
- `min_child_weight`: 3
- `colsample_bytree`: 0.8
- `eval_metric`: logloss
- `n_jobs`: 1

### Validation Method

- 5-fold Stratified Cross-Validation
- Shuffling enabled
- Random state: 42

Model selection was based primarily on mean validation PR-AUC.

---

## 5. Model Performance

### Model Comparison

| Model | ROC-AUC | PR-AUC |
|---|---:|---:|
| Dummy Baseline | 0.5000 | 0.1460 |
| Logistic Regression | 0.6994 | 0.3099 |
| XGBoost Attrition v2 | 0.7304 | 0.3684 |

### XGBoost v2 Additional Metrics

- Precision: 0.7400
- Recall: 0.0488
- F1 Score: 0.0912
- Accuracy: 0.8585

The model achieved better ROC-AUC and PR-AUC than the dummy baseline and logistic regression.

However, recall at the 0.5 threshold is very low, meaning that the model misses a substantial proportion of employees who actually leave.

### Cross-Validation Results

The model was evaluated across five stratified folds.

The fold results showed variation in performance, indicating that results may differ depending on the training and validation data distribution.

---

## 6. Calibration

Calibration evaluation:

- Brier Score: 0.1115
- Log Loss: 0.3699

Logistic Regression comparison:

- Brier Score: 0.2077
- Log Loss: 0.6075

The XGBoost model demonstrated better calibration-related scores than the logistic regression comparison model. No additional calibration adjustment was applied.

---

## 7. Risk Classification

The model was applied to 430 active employees.

### Risk Distribution

| Risk Category | Employees | Percentage |
|---|---:|---:|
| High | 43 | 10% |
| Medium | 86 | 20% |
| Low | 301 | 70% |
| **Total** | **430** | **100%** |

These risk bands are relative cohort-based groupings, not independently validated absolute probability thresholds.

They should not be interpreted as certainty that an employee will leave.

---

## 8. Explainability

SHAP was used to examine feature contributions to model predictions.

### Top Features by Mean Absolute SHAP Value

| Feature | Mean Absolute SHAP |
|---|---:|
| Highest Education | 0.3589 |
| Last Engagement Score | 0.3027 |
| Months Since Last Raise | 0.2475 |
| Tenure Months | 0.1977 |
| Manager Changes (12M) | 0.1824 |
| Employment Type | 0.1790 |
| WFH Share (3M) | 0.1609 |
| Role ID | 0.1571 |
| Compensation Ratio | 0.1307 |
| Last Performance Rating | 0.1111 |

SHAP values describe the contribution of features to model predictions. They do not establish causal relationships.

---

## 9. Fairness and Responsible Use

Fairness considerations are important because employee data may contain sensitive information or proxy variables.

### Current Safeguards

- Individual explanations use neutral language.
- Ten employee explanation records were reviewed.
- Features such as education, department, role, job level, work location, work mode, and employment type were excluded from individual displayed explanations.

However, these features remain available to the model and may influence predictions.

### Fairness Evaluation Limitations

- A comprehensive quantitative subgroup fairness evaluation has not been established.
- Proxy discrimination may still occur.
- Differences in predictions across employee groups have not been fully assessed.
- Excluding features from displayed explanations does not eliminate their influence on model predictions.

The model must not be described as proven fair.

---

## 10. Intended Use

The model is intended to:

- Support employee retention analysis
- Help HR identify employees who may benefit from supportive conversations
- Prioritize retention initiatives
- Assist workforce planning
- Support exploratory HR analytics

### Not Intended For

The model must not be used to:

- Automatically terminate employees
- Deny promotions
- Penalize employees
- Reduce compensation
- Make disciplinary decisions
- Label employees as certain to resign
- Replace HR professional judgment

---

## 11. Limitations and Risks

- Attrition patterns can change over time.
- Historical data may contain organizational biases.
- Prediction performance may vary across employee groups.
- Low recall at the 0.5 classification threshold limits detection of actual attrition cases.
- Features may reflect correlations rather than causes.
- Risk bands are relative rankings rather than validated absolute risk thresholds.
- Predictions may become inaccurate following organizational or workforce changes.
- Employee privacy and data protection must be maintained.
- Human review is required before any intervention.

---

## 12. Monitoring

The model should be monitored for:

- Changes in attrition rates
- Changes in feature distributions
- Changes in risk-band distributions
- Prediction performance degradation
- Feedback from HR reviewers
- Changes in employee demographics or workforce structure
- Data quality and missingness
- Potential subgroup disparities

The model should be retrained or reevaluated when significant data drift, performance degradation, or organizational changes are identified.

---

## 13. Model Artifact

- **Artifact Path:** `models/attrition-v2/attrition_v2_pipeline.joblib`
- **Model Version:** `attrition-v2`
- **Prediction Target:** Employee attrition within 12 months

---

## 14. Final Assessment

The Attrition Prediction Model v2 outperforms the dummy baseline and logistic regression comparison in ROC-AUC and PR-AUC.

It provides useful ranking and exploratory retention insights but has low recall at the default 0.5 threshold. It is therefore suitable only as a decision-support tool for HR analysis and retention planning.

