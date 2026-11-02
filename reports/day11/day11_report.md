# Day 11 – Resume Ranking Engine

## 1. Objective
Build a resume-ranking engine that scores resumes against job descriptions
using TF-IDF similarity and skill overlap. Evaluate its rankings against
human suitability labels.

## 2. Dataset
- Resumes: 185
- Job descriptions: 10
- Human-labelled resume-job pairs: 555
- Total model comparisons: 1,850

Evaluation uses only the 555 pairs that have human labels.

## 3. Matching Criteria
The ranking engine considers:
- Job title and job level relevance
- Required skill overlap
- Nice-to-have skill overlap
- TF-IDF text similarity

Required skill coverage contributes 75% of the skill-overlap score.
Nice-to-have skill coverage contributes 25%.

Final score:
- 60% TF-IDF similarity
- 40% skill-overlap score

Experience is extracted and reported but is not included in the score.

Candidate name, email, age, gender and college tier are excluded
from the ranking text and scoring formula.

## 4. Ranking Evaluation

| Metric | Result |
|---|---:|
| Precision@5 (macro average by job) | 0.96 |
| Recall@5 (global) | 0.5053 |
| NDCG@5 (macro average by job) | 0.9728 |
| Human-shortlisted candidates | 95 |
| Human shortlist candidates found in top 5 | 48 |
| False positives | 2 |
| False negatives | 47 |

Recall@5 is calculated as 48 / 95 = 50.53%.
Precision@5 and NDCG@5 are macro-averages across jobs.

High precision indicates that most candidates selected in the top five
were shortlisted by human reviewers. However, recall shows that the
model missed many human-shortlisted candidates.

## 5. Misranking Analysis

Five examples were reviewed: two false positives and three false negatives.

| Resume | Job | Type | Model rank | Human score | Explanation |
|---|---|---|---:|---:|---|
| RES-0119 | J02 | False positive | 3 | 3 | Matched Docker, Python and REST APIs, but missed PostgreSQL and System Design. |
| RES-0026 | J02 | False positive | 5 | 3 | Matched Docker, PostgreSQL and Python, but missed REST APIs and System Design. |
| RES-0081 | J01 | False negative | 6 | 4 | Matched four required skills but missed REST APIs; ranked just outside the top five. |
| RES-0175 | J03 | False negative | 6 | 4 | Matched four required skills but missed Statistics; ranked just outside the top five. |
| RES-0091 | J04 | False negative | 6 | 5 | Matched all listed required skills but still ranked outside the top five. |

These explanations are based on the available matching scores, skills
and reviewer labels; they are not confirmed explanations from reviewers.

## 6. Fairness Audit

The audit checked 185 resumes.

| Check | Detected |
|---|---:|
| Candidate name | 0 |
| Candidate email | 0 |
| Email pattern | 0 |
| Age expression | 0 |
| Gender label | 0 |
| College tier | 0 |

No prohibited information was detected in the ranking text.

This is a pattern-based audit, not proof that the system is free from
indirect bias. Job titles and certifications may still act as proxies.

## 7. Should Experience Alone Determine Ranking?

No. Years of experience alone do not measure how closely a candidate's
skills match a job.

Experience-only ranking could disadvantage:
- Fresh graduates and early-career candidates
- Career changers
- Candidates with career breaks
- Candidates with transferable skills
- Candidates from nontraditional career paths

Experience should be considered as context, not as the only measure
of suitability.

## 8. API Endpoint Idea

POST /api/v1/resume-rankings

Input:
- job_id
- resume_ids
- top_k

Output:
- ranked resume IDs
- final scores
- TF-IDF similarity
- skill-overlap score
- matched required skills
- missing required skills
- matched nice-to-have skills
- experience for recruiter reference

## 9. Conclusion

The resume-ranking engine successfully generated 1,850 resume-job
comparisons and evaluated 555 human-labelled pairs.

It achieved 0.96 Precision@5 and 0.9728 NDCG@5, with a global
Recall@5 of 50.53%.

The results show strong top-five precision but also indicate that
recall needs improvement. The five reviewed misrankings provide
examples for future improvements.