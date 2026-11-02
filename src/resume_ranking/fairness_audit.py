
import pandas as pd
import re
from pathlib import Path

DATA_DIR = Path("03_Data/csv")
OUTPUT_DIR = Path("reports/day11")

original = pd.read_csv(DATA_DIR / "resumes.csv")
features = pd.read_csv(OUTPUT_DIR / "resume_features.csv")

audit = original[["resume_id", "candidate_name", "email"]].merge(
    features[["resume_id", "ranking_text"]],
    on="resume_id",
    how="inner"
)

results = []

for _, row in audit.iterrows():
    text = str(row["ranking_text"])

    name = str(row["candidate_name"])
    email = str(row["email"])

    results.append({
        "resume_id": row["resume_id"],
        "name_present": (
            bool(name.strip()) and
            name.lower() in text.lower()
        ),
        "email_present": (
            bool(email.strip()) and
            email.lower() in text.lower()
        ),
        "email_pattern_present": bool(
            re.search(
                r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}\b",
                text
            )
        ),
        "age_expression_present": bool(
            re.search(
                r"\b\d{1,2}\s*(?:years?\s*old|yrs?\s*old)\b",
                text,
                flags=re.IGNORECASE
            )
        ),
        "gender_label_present": bool(
            re.search(
                r"\b(?:gender|sex)\s*[:\-]?\s*"
                r"(?:male|female|other)\b",
                text,
                flags=re.IGNORECASE
            )
        ),
        "college_tier_present": bool(
            re.search(
                r"\btier\s*[1-9]\b",
                text,
                flags=re.IGNORECASE
            )
        )
    })

audit_results = pd.DataFrame(results)

audit_results.to_csv(
    OUTPUT_DIR / "fairness_audit.csv",
    index=False
)

print("Fairness audit completed.")
print("Resumes audited:", len(audit_results))

print("\nDetected prohibited information:")
print(
    audit_results.drop(columns=["resume_id"])
    .sum()
    .to_string()
)

print("\nSaved:", OUTPUT_DIR / "fairness_audit.csv")
