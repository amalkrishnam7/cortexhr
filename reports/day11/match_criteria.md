# Day 11 - Resume Matching Criteria

## Objective
Rank resumes against job descriptions using TF-IDF text similarity
and skill overlap. Compare the results against human reviewer labels.

## Matching criteria

### 1. Required skills
Skills explicitly listed under required_skills in the job description.
These are the most important technical matching criteria.

### 2. Nice-to-have skills
Additional skills listed under nice_to_have_skills.
These provide additional evidence of suitability.

### 3. Resume text similarity
TF-IDF cosine similarity compares the job description with the
candidate's resume content.

### 4. Experience extraction
Extract explicitly stated years of experience from resume text.
Experience will be reported separately and will not contribute
to the initial ranking score.

## Initial scoring formula

Final Score = (0.60 * TF-IDF Similarity)
            + (0.40 * Skill Overlap)

Both components are normalized between 0 and 1.

## Fairness and exclusion rules

The ranking score must not use:
- Candidate name
- Email address
- Gender
- Age
- College tier

Names and contact details must be removed from the text used
for TF-IDF to prevent identity information from influencing similarity.

## Human evaluation

Use human_suitability_score and shortlist from
resume_job_labels.csv as evaluation references.

Report ranking quality using:
- Precision@5
- Top-5 shortlisted candidate hits
- NDCG@5 where the human suitability score is used as relevance

## Explainability

For each candidate-job pair, report:
- TF-IDF similarity
- Required skills matched
- Required skills missing
- Nice-to-have skills matched
- Skill overlap score
- Final ranking score

## Important limitation

The ranking is a decision-support tool, not an automated hiring decision.
Recruiters must review candidates and consider evidence beyond text similarity.
