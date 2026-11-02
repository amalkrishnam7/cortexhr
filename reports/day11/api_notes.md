# Resume Ranking API – Design Notes

## Endpoint

`POST /api/v1/resume-rankings`

## Purpose

Ranks candidate resumes against a selected job description using TF-IDF text similarity and required/nice-to-have skill overlap.

## Input

```json
{
  "job_id": "J01",
  "resume_ids": ["RES-0001", "RES-0002", "RES-0003"],
  "top_k": 5
}
```

- `job_id`: Job description identifier.
- `resume_ids`: Candidate resume identifiers to evaluate.
- `top_k`: Number of top-ranked candidates to return.

## Output

```json
{
  "job_id": "J01",
  "ranking_method": "TF-IDF + weighted skill overlap",
  "candidates": [
    {
      "resume_id": "RES-0001",
      "rank": 1,
      "final_score": 0.82,
      "tfidf_similarity": 0.75,
      "skill_overlap": 0.925,
      "matched_required_skills": ["Python", "SQL"],
      "missing_required_skills": ["REST APIs"],
      "matched_nice_skills": ["Docker"]
    }
  ]
}
```

*Example response values are illustrative, not actual candidate results.*

## Scoring method

- TF-IDF similarity: 60%
- Weighted skill overlap: 40%
- Required skills contribute 75% of the skill-overlap component.
- Nice-to-have skills contribute 25% of the skill-overlap component.

## Fairness considerations

The ranking score must not directly use candidate name, email, gender, age, or college tier. Years of experience is extracted for reporting but is not currently included in the score.

## Limitations

- Skill synonyms and different terminology may not match automatically.
- TF-IDF may overlook equivalent skills expressed differently.
- Missing keywords can reduce a candidate's ranking even when the candidate is suitable.
- The system should support recruiter review rather than make automatic hiring decisions.
