# Day 12 – Resume Screener Fairness Audit

## 1. Objective

The objective of this audit was to evaluate whether the resume screening system produces different scores when candidate identity-related attributes change while job-related information remains identical.

The audit used 25 counterfactual twin resume pairs and compared ranking quality before and after rerunning the existing identity-blind feature-selection pipeline.

## 2. Methodology

- Loaded 25 twin resume pairs from `resume_bias_pairs.csv`.
- Evaluated both resumes against 10 job descriptions.
- Generated 250 original-versus-twin score comparisons.
- Calculated the absolute score difference for each pair and job.
- Reviewed protected attributes using the validation dataset.
- Reran feature extraction and the ranking engine.
- Evaluated ranking quality using 555 human-labelled resume-job pairs.

The ranking formula remained:

- 60% TF-IDF similarity.
- 40% skill overlap.
- Experience was extracted for reporting but was not included in the scoring formula.

The ranking text used current job title, skills and certifications. Candidate names and college tier were not included.

## 3. Protected Attribute Review

The validation file `unlock_CX-12_resume_protected_attrs.csv` was used to inspect the protected attributes of the 25 twin pairs.

The review identified the following changes:

| Attribute change | Number of pairs |
|---|---:|
| Female → Male | 14 |
| Male → Female | 11 |
| Gender changes (total) | 25 |
| College tier also changes | 13 |
| Gender only changes | 12 |

The protected attribute column is named `inferred_gender` and contains Male and Female values. These are inferred attributes, not verified self-reported demographic information.

This review confirms that all 25 twin pairs involve a gender change. In 13 pairs, college tier also changes, while in the remaining 12 pairs only the gender-coded name changes.

## 4. Fairness Results

The absolute score gap was calculated for each twin pair and job.

| Measurement | Before | After |
|---|---:|---:|
| Twin pairs | 25 | 25 |
| Comparisons | 250 | 250 |
| Average score gap | 0.000000 | 0.000000 |
| Maximum score gap | 0.000000 | 0.000000 |
| Pairs with non-zero average gap | 0 | 0 |

All 250 comparisons produced identical scores for the original and twin resumes.

The baseline gap was already zero. Therefore, the after-test confirms that the existing identity-blind feature-selection approach maintained the result; it does not demonstrate a numerical reduction in the fairness gap.

## 5. Ranking Quality Comparison

Ranking quality was evaluated using the same 555 human-labelled resume-job pairs.

| Metric | Before | After |
|---|---:|---:|
| Precision@5 | 0.960000 | 0.960000 |
| Recall@5 | 0.505263 | 0.505263 |
| NDCG@5 | 0.972776 | 0.972776 |
| False positives | 2 | 2 |

The three ranking-quality metrics remained unchanged after the rerun.

This indicates that the existing identity-blind feature-selection approach maintained the measured ranking quality.

## 6. Fairness Statement

**What was tested:**

Twenty-five counterfactual twin resume pairs were tested across ten jobs. The pairs changed inferred gender in all 25 cases and college tier in 13 cases, while the task specified that skills and experience remained identical.

**What was found:**

The screening system produced identical scores for all 250 comparisons. The average and maximum score gaps were both zero before and after rerunning the existing feature-selection pipeline. Ranking quality also remained unchanged.

**What remains:**

This audit does not prove that the complete recruitment system is free from bias. It tests only the selected resume pairs and attributes. It does not establish fairness in interview selection, hiring decisions, group-level outcomes or real-world applicant experiences. Inferred gender may also be inaccurate. Indirect bias through job titles, certifications or other features has not been ruled out.


## 7. Equal Accuracy Does Not Mean Equal Treatment

A model can achieve the same overall accuracy for different groups while treating individuals or groups differently.

For example, two demographic groups could have the same overall accuracy but different false-positive rates, false-negative rates or selection rates.

Therefore, overall accuracy and ranking quality alone cannot establish fairness. Fairness requires additional evaluation of individual and group outcomes.

## 8. Fairness and Accuracy Trade-off: Who Decides?

The acceptable trade-off should not be decided by the model developer alone.

It should be determined through a documented governance process involving:

- HR and recruitment decision-makers.
- Data science and model development teams.
- Legal and compliance representatives.
- Relevant organizational stakeholders.
- Input from affected candidates where appropriate.

The decision should consider fairness, job relevance, accuracy, legal requirements and the potential harm caused by unequal treatment.


## 9. Conclusion

The Day 12 counterfactual fairness audit successfully evaluated 25 twin pairs across 10 jobs.

The existing ranking pipeline produced zero observed score gaps for the tested changes in inferred gender and college tier. Ranking quality remained unchanged, with Precision@5 of 0.96, Recall@5 of 0.505263 and NDCG@5 of 0.972776.

## 10. Evidence Files

All evidence is stored in `reports/day12/`:

- `baseline_twin_scores.csv`
- `before_gap_table.csv`
- `protected_attribute_review.csv`
- `after_twin_scores.csv`
- `after_gap_table.csv`
- `fairness_comparison.csv`
- `ranking_quality_by_job.csv`
- `ranking_quality_summary.csv`
- `ranking_quality_comparison.csv`
- `day12_fairness_report.md`