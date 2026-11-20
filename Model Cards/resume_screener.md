# Model Card — Resume Screening / Ranking Engine

## 1. Model Overview

**Model Name:** CortexHR Resume Screening and Ranking Engine  
**Model Type:** Hybrid Text Similarity and Rule-Based Scoring System  
**Task:** Resume-to-job matching and candidate ranking  
**Framework:** Python, Pandas, Scikit-learn  
**Status:** Experimental / Internal Prototype

The Resume Screening and Ranking Engine compares candidate resume information against job descriptions and produces ranked candidate lists for individual job openings.

It combines textual similarity using TF-IDF and cosine similarity with explicit skill-overlap calculations. Candidates are ranked using a weighted final score.

This system is a scoring and ranking engine, not a supervised machine-learning classifier trained to predict hiring outcomes.

---

## 2. Intended Use

### Primary Intended Use

- Assist recruiters in identifying resumes relevant to a particular job.
- Compare candidate skills against required and preferred job skills.
- Generate ranked candidate lists.
- Provide matched and missing skill information to support recruiter review.
- Support human decision-making in recruitment.

### Out-of-Scope Uses

- Automatic rejection of candidates.
- Automatic hiring decisions.
- Making final employment decisions without human review.
- Predicting employee performance or success solely from resume scores.
- Treating ranking scores as probabilities of job success.

---

## 3. Data

### Input Data

The ranking engine uses:

- Resume features from `reports/day11/resume_features.csv`
- Job descriptions from `03_Data/csv/job_descriptions.csv`
- Job features from `reports/day11/job_features.csv`

Resume ranking text is sourced from the `ranking_text` field.

Candidate skill information is sourced from the `skills` field.

Job-related information includes:

- Job title
- Job level
- Required skills
- Nice-to-have skills

### Bias Testing Dataset

File:

`03_Data/csv/resume_bias_pairs.csv`

Dataset characteristics:

| Property | Value |
|---|---:|
| Number of paired tests | 25 |
| Number of columns | 8 |
| Missing values | 0 |
| Duplicate records | 0 |
| Skills identical across pairs | Yes |
| Experience identical across pairs | Yes |
| Expected score difference | 0 |

The dataset contains paired resumes intended to test scoring consistency when gender-coded candidate names and, in selected cases, college tier are changed while skills and experience remain identical.

---

## 4. Preprocessing and Feature Extraction

### Resume Text

The ranking engine uses the `ranking_text` field from the resume feature dataset.

### Job Text

Job text is constructed using:

- Job title
- Job level
- Required skills
- Nice-to-have skills

### TF-IDF Configuration

| Parameter | Configuration |
|---|---|
| lowercase | `True` |
| stop_words | `english` |
| ngram_range | `(1, 2)` |

The TF-IDF vectorizer represents resume and job-description text using unigram and bigram features.

The vectorizer is fitted on the combined resume and job text documents.

### Similarity Calculation

Cosine similarity is calculated between resume and job TF-IDF vectors.

---

## 5. Skill Matching

Candidate skills, required job skills, and preferred skills are parsed into lowercase skill sets.

### Required Skill Coverage

Required skill coverage measures the proportion of job-required skills present in the candidate's skill set.

### Preferred Skill Coverage

Preferred skill coverage measures the proportion of nice-to-have skills present in the candidate's skill set.

### Skill Overlap Formula

Skill overlap gives more weight to required skills than preferred skills:

- Required skill coverage: 75%
- Nice-to-have skill coverage: 25%

\[
\text{Skill Overlap}
=
0.75(\text{Required Skill Coverage})
+
0.25(\text{Nice Skill Coverage})
\]

---

## 6. Final Ranking Score

The final score combines text similarity and skill overlap.

\[
\text{Final Score}
=
0.60(\text{TF-IDF Similarity})
+
0.40(\text{Skill Overlap})
\]

| Component | Weight |
|---|---:|
| TF-IDF text similarity | 60% |
| Skill overlap | 40% |

Candidates are ranked independently for each job using the final score in descending order.

The ranking implementation uses `rank(method="first")` to assign ranks when scores are tied.

### Information Recorded

The ranking output includes:

- Resume ID
- Job ID
- Job title
- TF-IDF similarity
- Required skill coverage
- Nice-to-have skill coverage
- Skill overlap
- Matched required skills
- Missing required skills
- Matched nice-to-have skills
- Experience years
- Final score
- Candidate rank

---

## 7. Ranking Evaluation

The ranking system was evaluated across 10 jobs using 555 labelled pairs.

### Evaluation Results

| Metric | Result |
|---|---:|
| Jobs evaluated | 10 |
| Labelled pairs evaluated | 555 |
| Average Precision@5 | 0.9600 |
| Average Recall@5 | 0.5053 |
| Average NDCG@5 | 0.9728 |
| Total top-5 shortlist hits | 48 |
| Total human-shortlisted candidates | 95 |
| False positives | 2 |

### Interpretation

The evaluation reports strong top-five ranking quality, reflected in the Average Precision@5 and Average NDCG@5 values.

Average Recall@5 indicates that the top-five lists capture approximately 50.53% of the relevant candidates represented in the evaluation labels.

These results measure ranking quality against the available evaluation labels. They do not establish that the system predicts job performance, hiring success, or the quality of future employees.

---

## 8. Fairness Evaluation

### Twin-Resume Testing

The system was evaluated using 25 paired resumes across 10 jobs per pair.

Tested changes included:

- Gender-coded candidate names.
- College tier in selected pairs.

Skills and experience were kept identical across the pairs.

### Results

| Fairness Metric | Result |
|---|---:|
| Resume pairs tested | 25 |
| Jobs per pair | 10 |
| Total comparisons | 250 |
| Average score gap | 0.00 |
| Maximum score gap | 0.00 |
| Expected score gap | 0.00 |

All 25 twin-resume pairs produced zero average and maximum score gaps across the jobs tested.

### Fairness Interpretation

This result provides evidence that the ranking engine was insensitive to the tested name and college-tier changes in the specific twin-resume experiment.

It does not establish that the system is universally unbiased. The evaluation is limited to the attributes, resumes, jobs, and test conditions represented in the dataset.

Broader fairness evaluation is required before any real recruitment use.

---

## 9. Risks and Responsible Use

### Potential Risks

- Resume wording may affect similarity scores.
- Candidates with equivalent skills may describe them differently.
- Missing or incomplete resume information may reduce ranking scores.
- TF-IDF similarity may favor resumes using terminology similar to job descriptions.
- Skill extraction and normalization may not recognize all equivalent skills.
- The ranking system may reproduce bias present in source data or job descriptions.
- Ranking quality metrics do not establish fairness or job-related validity.
- A candidate with a lower ranking may still be highly qualified.

### Mitigation

- Use rankings as recruiter-assistance signals only.
- Do not automatically reject candidates based on ranking position.
- Provide matched and missing skills for review.
- Keep human recruiters responsible for decisions.
- Review job descriptions and required skills for inappropriate criteria.
- Continue testing with paired resumes and additional fairness scenarios.
- Evaluate the system across different roles and candidate groups.

---

## 10. Limitations

- The system relies on text similarity and predefined skill matching.
- It does not understand resume context as a human recruiter does.
- Equivalent skills may be expressed using different terminology.
- TF-IDF may not capture semantic meaning beyond word and phrase overlap.
- Score weights are manually configured.
- The system does not predict actual job performance.
- The evaluation covers only 10 jobs and the available labelled pairs.
- Twin-resume tests are limited to 25 pairs and the attributes tested.
- No comprehensive demographic fairness assessment has been completed.
- Ranking scores should not be interpreted as probabilities or guarantees of candidate suitability.

---

## 11. Outputs and Reports

The ranking engine generates:

`reports/day11/resume_rankings.csv`

The output includes candidate-job scores, skill matching information, and candidate ranks.

Evaluation reports include:

- `reports/day11/ranking_quality_summary.csv`
- `reports/day11/ranking_quality_by_job.csv`
- `reports/day12/ranking_quality_summary.csv`
- `reports/day12/ranking_quality_by_job.csv`
- `reports/day12/ranking_quality_comparison.csv`
- `reports/day11/misranking_analysis.csv`
- `reports/day18/twin_resume_comparison.csv`
- `reports/day18/twin_resume_gap_summary.csv`

---


## 13. Human Oversight

The Resume Screening and Ranking Engine is designed only to assist human recruiters.

Its ranking scores must not be treated as final hiring recommendations or used as the sole basis for candidate rejection, selection, or other employment decisions.

Human recruiters must independently review candidate qualifications, experience, skills, context, and relevant evidence before making recruitment decisions.
