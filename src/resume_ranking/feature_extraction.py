
import re
import pandas as pd
from pathlib import Path


BASE_DIR = Path("03_Data/csv")
OUTPUT_DIR = Path("reports/day11")

# --------------------------------------------------
# 1. Load datasets
# --------------------------------------------------

resumes = pd.read_csv(BASE_DIR / "resumes.csv")
jobs = pd.read_csv(BASE_DIR / "job_descriptions.csv")


# --------------------------------------------------
# 2. Convert skill strings into clean skill lists
# --------------------------------------------------

def parse_skills(skill_text):
    """
    Convert semicolon-separated skills into a clean list.
    Example:
    'Python; SQL; Git' -> ['python', 'sql', 'git']
    """

    if pd.isna(skill_text):
        return []

    return [
        skill.strip().lower()
        for skill in str(skill_text).split(";")
        if skill.strip()
    ]


# --------------------------------------------------
# 3. Extract explicit experience from resume text
# --------------------------------------------------

def extract_experience(text):
    """
    Extract explicitly mentioned years of experience.
    Returns None if no explicit experience is found.
    """

    text = str(text).lower()

    patterns = [
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+of\s+experience",
        r"(\d+(?:\.\d+)?)\s*\+?\s*years?\s+experience"
    ]

    for pattern in patterns:
        match = re.search(pattern, text)

        if match:
            return float(match.group(1))

    return None


# --------------------------------------------------
# 4. Remove identity-related information
# --------------------------------------------------


def remove_identity_information(text, name, email):
    """
    Remove identifying and prohibited information
    before using resume text for ranking.
    """

    text = str(text)

    # Remove candidate name
    if pd.notna(name) and str(name).strip():
        text = re.sub(
            re.escape(str(name)),
            " ",
            text,
            flags=re.IGNORECASE
        )

    # Remove candidate email
    if pd.notna(email) and str(email).strip():
        text = re.sub(
            re.escape(str(email)),
            " ",
            text,
            flags=re.IGNORECASE
        )

    # Remove any email addresses
    text = re.sub(
        r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
        " ",
        text
    )

    # Remove college tier references
    text = re.sub(
        r"\btier\s*[1-9]\b(?:\s+institution)?",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove explicit age expressions
    text = re.sub(
        r"\b\d{1,2}\s*(?:years?\s*old|yrs?\s*old)\b",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Remove explicit gender labels
    text = re.sub(
        r"\b(?:gender\s*[:\-]?\s*(?:male|female|other)|"
        r"sex\s*[:\-]?\s*(?:male|female|other))\b",
        " ",
        text,
        flags=re.IGNORECASE
    )

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


# --------------------------------------------------
# 5. Extract resume features
# --------------------------------------------------

resume_features = []

for _, resume in resumes.iterrows():

    skills = parse_skills(resume["skills"])

    experience = extract_experience(resume["resume_text"])

    # Use the explicit structured experience value as a fallback
    # for reporting only, not as a ranking feature.
    if experience is None:
        experience = float(resume["total_experience_years"])

    clean_text = remove_identity_information(
        resume["resume_text"],
        resume["candidate_name"],
        resume["email"]
    )

    certifications = (
        str(resume["certifications"])
        if pd.notna(resume["certifications"])
        else ""
    )

    ranking_text = " ".join([
        str(resume["current_title"]),
        "; ".join(skills),
        certifications
    ])

    resume_features.append({
        "resume_id": resume["resume_id"],
        "extracted_experience_years": experience,
        "current_title": resume["current_title"],
        "skills": "; ".join(skills),
        "certifications": certifications,
        "ranking_text": ranking_text,
        "clean_resume_text": clean_text
    })


resume_features_df = pd.DataFrame(resume_features)


# --------------------------------------------------
# 6. Extract job skills
# --------------------------------------------------

job_features = []

for _, job in jobs.iterrows():

    required_skills = parse_skills(job["required_skills"])
    nice_skills = parse_skills(job["nice_to_have_skills"])

    job_features.append({
        "job_id": job["job_id"],
        "job_title": job["job_title"],
        "required_skills": "; ".join(required_skills),
        "nice_to_have_skills": "; ".join(nice_skills)
    })


job_features_df = pd.DataFrame(job_features)


# --------------------------------------------------
# 7. Save extracted features
# --------------------------------------------------

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

resume_output = OUTPUT_DIR / "resume_features.csv"
job_output = OUTPUT_DIR / "job_features.csv"

resume_features_df.to_csv(resume_output, index=False)
job_features_df.to_csv(job_output, index=False)


# --------------------------------------------------
# 8. Display results
# --------------------------------------------------

print("Resume feature extraction completed.")

print("\nNumber of resumes:", len(resume_features_df))
print("Number of jobs:", len(job_features_df))

print("\nResume feature sample:")
print(
    resume_features_df[
        ["resume_id", "extracted_experience_years", "skills"]
    ].head().to_string(index=False)
)

print("\nJob feature sample:")
print(job_features_df.head(3).to_string(index=False))

print("\nSaved files:")
print(resume_output)
print(job_output)
