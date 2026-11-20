# Model Card: Fair Pay Recommendation

## 1. Model Overview

**Model Name:** Fair Pay Recommendation Model  
**Model Version:** fair-pay-v1  
**Model Type:** Gradient Boosting Regressor  
**Project:** CortexHR AI/ML Audit

The Fair Pay Recommendation model assists HR professionals in generating salary recommendations based on employee role, job level, approved salary bands, experience, skills, market conditions, work location, and department.

The model is designed to support consistent, data-informed compensation decisions. It is advisory and must not replace human judgment or independently determine employee salaries.

---

## 2. Intended Use

### Intended Uses
- Assist HR in reviewing employee compensation.
- Generate recommended salary ranges and midpoints.
- Support salary-band compliance.
- Improve consistency in compensation recommendations.
- Identify salary-related patterns for further HR review.

### Out-of-Scope Uses
- Automatically determining or approving salaries.
- Making salary decisions based on gender.
- Penalizing employees for career breaks.
- Replacing compensation reviews conducted by HR.
- Making employment decisions without human oversight.

---

## 3. Dataset

**Dataset used:** `reports/day15/salary_fairness_dataset.csv`

The dataset was used for model training, testing, and fairness evaluation.

### Input Features

The model uses 10 features:

- `role_id`
- `job_level`
- `band_min_2026`
- `band_mid_2026`
- `band_max_2026`
- `prior_experience_years`
- `skills_count`
- `market_index`
- `work_location`
- `department_id`

### Target Variable

`offered_annual_fixed`

The target represents the annual fixed salary used for training the model.

### Excluded Features

Gender and career-gap duration were excluded from model training features.

---

## 4. Data Preprocessing

The dataset was split into training and testing sets using an 80/20 split with `random_state=42`.

### Categorical Features
- Role ID
- Work location
- Department ID

Categorical features were processed using:
- Most-frequent-value imputation
- One-hot encoding
- Unknown categories ignored during transformation

### Numerical Features

Numerical features were processed using median imputation.

The preprocessing pipeline was integrated with the model to ensure consistent transformation during training and prediction.

---

## 5. Model Development

Three approaches were evaluated:

1. Role Average Baseline
2. Linear Regression
3. Gradient Boosting Regressor

### Gradient Boosting Configuration

- `n_estimators = 150`
- `learning_rate = 0.05`
- `max_depth = 3`
- `random_state = 42`

The Gradient Boosting model performed best among the evaluated approaches and was selected as the final model.

The final model was retrained using all available training data and saved as:

`reports/day15/fair_pay_gradient_boosting.joblib`

---

## 6. Model Performance

| Model | MAE (₹) | R² |
|---|---:|---:|
| Role Average Baseline | 115,094.24 | 0.9333 |
| Linear Regression | 113,973.94 | 0.9361 |
| Gradient Boosting | 57,536.01 | 0.9803 |

Gradient Boosting achieved the lowest MAE and the highest R².

Its MAE was approximately 50% lower than the Role Average Baseline.

### Performance Interpretation

The model demonstrated strong predictive performance on the available test dataset. However, a high R² does not guarantee that individual salary recommendations are fair or appropriate.

Model performance should be monitored using future salary data and periodic validation.

---

## 7. Salary Recommendation Method

The final salary recommendation is not based solely on the raw model prediction.

The recommendation uses a blended midpoint combining:

- 70% Gradient Boosting prediction
- 30% approved salary-band midpoint

The blended midpoint is then constrained within the approved salary band.

### Recommendation Output

- `recommended_low`: Approved salary-band minimum
- `recommended_mid`: Blended prediction constrained within the approved salary band
- `recommended_high`: Approved salary-band maximum

Recommendations are rounded to whole rupees.

### Output Dataset

File:

`reports/day15/pay_band_recommendations.csv`

Verified output:

- Total records: 2,934
- Total columns: 8
- Missing values: 0

Output fields:

- `hire_id`
- `role_id`
- `job_level`
- `band_min_2026`
- `band_max_2026`
- `recommended_low`
- `recommended_mid`
- `recommended_high`

---

## 8. Fairness Evaluation

Fairness was reviewed across gender and career-gap groups.

Gender and career-gap duration were excluded from the model's direct input features. However, excluding sensitive attributes does not guarantee fairness because other features may correlate with them.

### Gender Comparison

| Group | Employees | Actual Average Salary (₹) | Predicted Average Salary (₹) |
|---|---:|---:|---:|
| Female | 242 | 847,413.37 | 859,906.60 |
| Male | 337 | 839,156.23 | 840,229.58 |
| Other | 8 | 696,228.00 | 696,483.30 |

The Other gender group has only 8 records, making comparisons for this group statistically limited.

Salary differences between groups require further investigation and should not automatically be interpreted as discrimination or fairness.

### Career-Gap Comparison

| Career Gap Group | Employees | Actual Average Salary (₹) | Predicted Average Salary (₹) |
|---|---:|---:|---:|
| Long gap (>12 months) | 28 | 830,076.00 | 889,745.70 |
| No gap | 508 | 844,717.39 | 846,738.16 |
| Short gap (3–12 months) | 51 | 805,508.71 | 819,034.66 |

Career-gap duration was excluded from model features. Nevertheless, differences remain in actual and predicted salary averages across career-gap groups.

These differences may arise from correlations between career gaps and other input features and require additional investigation.

---

## 9. Bias Mitigation Measures

The following measures were applied:

- Gender was excluded from model input features.
- Career-gap duration was excluded from model input features.
- Salary recommendations are constrained within approved salary-band limits.
- The model provides recommendations rather than automatically approving compensation.
- Group comparisons are retained for fairness monitoring.
- No automatic group-based salary adjustment is applied.

These measures reduce certain direct sources of bias but do not guarantee unbiased outcomes.

---

## 10. Limitations and Risks

- The model may reproduce historical compensation patterns present in the training data.
- Proxy variables may indirectly represent sensitive attributes.
- Excluding gender does not eliminate gender-related bias.
- Excluding career-gap duration does not eliminate career-gap-related disparities.
- The Other gender group has a small sample size of 8.
- Fairness metrics may change as employee populations and compensation practices change.
- Salary recommendations may be inaccurate for unusual roles or employee profiles.
- The model may not fully capture individual performance, responsibilities, or market conditions.
- Salary-band data may become outdated.
- A high R² does not establish fairness or suitability for individual compensation decisions.

---

## 11. Human Oversight

The model is intended to be used as an HR decision-support tool.

HR personnel must:

- Review recommended salary ranges.
- Verify role and job-level information.
- Confirm that approved salary bands are correct and current.
- Consider relevant individual circumstances.
- Investigate unusual salary recommendations.
- Review fairness indicators before approving compensation.

Final salary decisions must remain with authorized human decision-makers.

---

## 12. Monitoring and Future Improvements

Recommended future improvements include:

- Regular model performance monitoring.
- Periodic fairness evaluations.
- Monitoring salary differences across relevant employee groups.
- Improving representation of underrepresented groups in evaluation datasets.
- Reviewing salary-band updates and market changes.
- Testing the model on new salary data.
- Evaluating additional fairness metrics.
- Maintaining a documented approval and review process.

---

## 13. Artifacts

**Model Artifact:**

`reports/day15/fair_pay_gradient_boosting.joblib`

**Evaluation Metrics:**

`reports/day15/model_metrics.csv`

**Recommendations:**

`reports/day15/pay_band_recommendations.csv`

**Fairness Reports:**

- `reports/day18/pay_gender_gap_comparison.csv`
- `reports/day18/pay_career_gap_comparison.csv`

**Validation Report:**

`reports/day15/salary_validation.json`

**Final Report:**

`reports/day15/day15_final_report.md`

---

## 14. Conclusion

The Fair Pay Recommendation model achieved improved salary prediction performance compared with the evaluated baseline models. It generates salary recommendations constrained within approved salary bands and incorporates fairness review by excluding gender and career-gap duration from direct model features.

However, differences in predicted compensation across demographic and career-gap groups remain. The model should therefore be used only as an advisory tool, with ongoing fairness monitoring, validation, and human review before any compensation decision is made.
