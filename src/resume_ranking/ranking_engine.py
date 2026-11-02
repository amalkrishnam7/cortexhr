
import pandas as pd
from pathlib import Path
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. File paths
# --------------------------------------------------

BASE_DIR = Path("03_Data/csv")
OUTPUT_DIR = Path("reports/day11")

resumes = pd.read_csv(OUTPUT_DIR / "resume_features.csv")
jobs = pd.read_csv(BASE_DIR / "job_descriptions.csv")
job_features = pd.read_csv(OUTPUT_DIR / "job_features.csv")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# --------------------------------------------------
# 2. Helper function to parse skills
# --------------------------------------------------

def parse_skills(value):

    if pd.isna(value):
        return set()

    return {
        skill.strip().lower()
        for skill in str(value).split(";")
        if skill.strip()
    }


# --------------------------------------------------
# 3. Prepare job text using job-related fields only
# --------------------------------------------------

job_texts = []

for _, job in jobs.iterrows():

    text = " ".join([
        str(job["job_title"]),
        str(job["job_level"]),
        str(job["required_skills"]),
        str(job["nice_to_have_skills"])
    ])

    job_texts.append(text)

# --------------------------------------------------
# 4. Prepare resume text
# --------------------------------------------------

resume_texts = resumes["ranking_text"].fillna("").tolist()


# --------------------------------------------------
# 5. TF-IDF vectorization
# --------------------------------------------------

documents = resume_texts + job_texts

vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words="english",
    ngram_range=(1, 2)
)

tfidf_matrix = vectorizer.fit_transform(documents)

resume_matrix = tfidf_matrix[:len(resume_texts)]
job_matrix = tfidf_matrix[len(resume_texts):]

similarity_matrix = cosine_similarity(
    resume_matrix,
    job_matrix
)


# --------------------------------------------------
# 6. Skill overlap calculation
# --------------------------------------------------

results = []

for resume_index, resume in resumes.iterrows():

    candidate_skills = parse_skills(resume["skills"])

    for job_index, job in jobs.iterrows():

        required_skills = parse_skills(job["required_skills"])
        nice_skills = parse_skills(job["nice_to_have_skills"])

        matched_required = candidate_skills & required_skills
        missing_required = required_skills - candidate_skills

        matched_nice = candidate_skills & nice_skills

        # Required skills carry greater weight.
        required_coverage = (
            len(matched_required) / len(required_skills)
            if required_skills else 0
        )

        nice_coverage = (
            len(matched_nice) / len(nice_skills)
            if nice_skills else 0
        )

        # Skill overlap: 75% required + 25% preferred.
        skill_overlap = (
            0.75 * required_coverage
            + 0.25 * nice_coverage
        )

        tfidf_score = float(
            similarity_matrix[resume_index, job_index]
        )

        final_score = (
            0.60 * tfidf_score
            + 0.40 * skill_overlap
        )

        results.append({

            "resume_id": resume["resume_id"],
            "job_id": job["job_id"],
            "job_title": job["job_title"],

            "tfidf_similarity": tfidf_score,

            "required_skill_coverage": required_coverage,
            "nice_skill_coverage": nice_coverage,

            "skill_overlap": skill_overlap,

            "matched_required_skills": "; ".join(
                sorted(matched_required)
            ),

            "missing_required_skills": "; ".join(
                sorted(missing_required)
            ),

            "matched_nice_skills": "; ".join(
                sorted(matched_nice)
            ),

            "experience_years": resume[
                "extracted_experience_years"
            ],

            "final_score": final_score
        })


# --------------------------------------------------
# 7. Create ranking dataframe
# --------------------------------------------------

rankings = pd.DataFrame(results)

rankings["rank"] = (
    rankings.groupby("job_id")["final_score"]
    .rank(method="first", ascending=False)
    .astype(int)
)

rankings = rankings.sort_values(
    ["job_id", "rank"]
)


# --------------------------------------------------
# 8. Save ranking results
# --------------------------------------------------

output_file = OUTPUT_DIR / "resume_rankings.csv"

rankings.to_csv(output_file, index=False)


# --------------------------------------------------
# 9. Display sample results
# --------------------------------------------------

print("Ranking engine completed.")

print("Total resume-job comparisons:", len(rankings))

print("\nTop 5 candidates for each of the first 3 jobs:")

for job_id in jobs["job_id"].head(3):

    top_candidates = rankings[
        rankings["job_id"] == job_id
    ].head(5)

    print("\nJob:", job_id)

    print(
        top_candidates[
            [
                "resume_id",
                "job_title",
                "tfidf_similarity",
                "skill_overlap",
                "final_score",
                "rank"
            ]
        ].to_string(index=False)
    )

print("\nSaved ranking file:", output_file)
