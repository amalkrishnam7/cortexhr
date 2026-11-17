from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


PROJECT_ROOT = Path(__file__).resolve().parents[4]


def parse_skills(value):
    if pd.isna(value):
        return set()

    return {
        skill.strip().lower()
        for skill in str(value).split(";")
        if skill.strip()
    }


class ResumeRankingService:
    def __init__(self):
        resume_file = PROJECT_ROOT / "reports/day11/resume_features.csv"
        job_file = PROJECT_ROOT / "03_Data/csv/job_descriptions.csv"

        if not resume_file.exists():
            raise FileNotFoundError(f"Resume dataset not found: {resume_file}")

        if not job_file.exists():
            raise FileNotFoundError(f"Job dataset not found: {job_file}")

        self.resumes = pd.read_csv(resume_file)
        self.jobs = pd.read_csv(job_file)

        self._validate_data()

    def _validate_data(self):
        required_resume_columns = {
            "resume_id",
            "extracted_experience_years",
            "skills",
            "ranking_text",
        }

        required_job_columns = {
            "job_id",
            "job_title",
            "required_skills",
            "nice_to_have_skills",
        }

        if not required_resume_columns.issubset(self.resumes.columns):
            raise ValueError("Resume dataset is missing required columns.")

        if not required_job_columns.issubset(self.jobs.columns):
            raise ValueError("Job dataset is missing required columns.")

        if self.resumes.empty or self.jobs.empty:
            raise ValueError("Resume or job dataset is empty.")

    def rank_candidates(self, job_id: str, top_k: int = 10):
        selected_jobs = self.jobs[
            self.jobs["job_id"].astype(str) == str(job_id)
        ]

        if selected_jobs.empty:
            raise ValueError(f"Unknown job_id: {job_id}")

        job = selected_jobs.iloc[0]

        job_texts = []

        for _, job_row in self.jobs.iterrows():
            text = " ".join([
                str(job_row["job_title"]),
                str(job_row["job_level"]),
                str(job_row["required_skills"]),
                str(job_row["nice_to_have_skills"]),
            ])
            job_texts.append(text)

        resume_texts = (
            self.resumes["ranking_text"].fillna("").astype(str).tolist()
        )

        documents = resume_texts + job_texts

        vectorizer = TfidfVectorizer(
            lowercase=True,
            stop_words="english",
            ngram_range=(1, 2),
        )

        tfidf_matrix = vectorizer.fit_transform(documents)

        resume_matrix = tfidf_matrix[:len(resume_texts)]
        job_matrix = tfidf_matrix[len(resume_texts):]

        job_index = self.jobs.index[
            self.jobs["job_id"].astype(str) == str(job_id)
        ][0]

        similarities = cosine_similarity(
            resume_matrix,
            job_matrix[job_index],
        ).flatten()

        required_skills = parse_skills(job["required_skills"])
        nice_skills = parse_skills(job["nice_to_have_skills"])

        results = []

        for index, (_, resume) in enumerate(self.resumes.iterrows()):
            candidate_skills = parse_skills(resume["skills"])

            matched_required = candidate_skills & required_skills
            missing_required = required_skills - candidate_skills
            matched_nice = candidate_skills & nice_skills

            required_coverage = (
                len(matched_required) / len(required_skills)
                if required_skills else 0.0
            )

            nice_coverage = (
                len(matched_nice) / len(nice_skills)
                if nice_skills else 0.0
            )

            skill_overlap = (
                0.75 * required_coverage
                + 0.25 * nice_coverage
            )

            tfidf_score = float(similarities[index])

            final_score = (
                0.60 * tfidf_score
                + 0.40 * skill_overlap
            )

            experience = resume["extracted_experience_years"]

            results.append({
                "resume_id": str(resume["resume_id"]),
                "job_id": str(job["job_id"]),
                "job_title": str(job["job_title"]),
                "tfidf_similarity": round(tfidf_score, 6),
                "required_skill_coverage": round(required_coverage, 6),
                "nice_skill_coverage": round(nice_coverage, 6),
                "skill_overlap": round(skill_overlap, 6),
                "matched_required_skills": sorted(matched_required),
                "missing_required_skills": sorted(missing_required),
                "matched_nice_skills": sorted(matched_nice),
                "experience_years": (
                    None if pd.isna(experience) else float(experience)
                ),
                "final_score": round(final_score, 6),
            })

        results.sort(key=lambda item: item["final_score"], reverse=True)

        for rank, result in enumerate(results, start=1):
            result["rank"] = rank

        return results[:top_k]
