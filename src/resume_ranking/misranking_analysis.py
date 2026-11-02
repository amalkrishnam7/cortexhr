
import pandas as pd
from pathlib import Path

OUTPUT_DIR = Path("reports/day11")
DATA_DIR = Path("03_Data/csv")

rankings = pd.read_csv(OUTPUT_DIR / "resume_rankings.csv")
labels = pd.read_csv(DATA_DIR / "resume_job_labels.csv")

# Join rankings with human labels
data = rankings.merge(
    labels,
    on=["resume_id", "job_id"],
    how="inner"
)

# Rank candidates only within the human-labelled pairs
data = data.sort_values(
    ["job_id", "final_score"],
    ascending=[True, False]
).copy()

data["labelled_rank"] = (
    data.groupby("job_id")["final_score"]
    .rank(method="first", ascending=False)
    .astype(int)
)

# Identify disagreements between model and human reviewers
data["error_type"] = ""

data.loc[
    (data["labelled_rank"] <= 5) &
    (data["shortlist"] == "N"),
    "error_type"
] = "False Positive"

data.loc[
    (data["labelled_rank"] > 5) &
    (data["shortlist"] == "Y"),
    "error_type"
] = "False Negative"

errors = data[data["error_type"] != ""].copy()

# Select all false positives, then the closest false negatives
false_positives = errors[
    errors["error_type"] == "False Positive"
].sort_values("labelled_rank")

false_negatives = errors[
    errors["error_type"] == "False Negative"
].sort_values("labelled_rank")

selected = pd.concat([
    false_positives,
    false_negatives.head(max(0, 5 - len(false_positives)))
])

# Keep the analysis focused on explainable evidence
columns = [
    "resume_id",
    "job_id",
    "job_title",
    "error_type",
    "labelled_rank",
    "final_score",
    "tfidf_similarity",
    "skill_overlap",
    "matched_required_skills",
    "missing_required_skills",
    "matched_nice_skills",
    "experience_years",
    "human_suitability_score",
    "shortlist",
    "reviewer_note"
]

selected = selected[columns]

output_file = OUTPUT_DIR / "misranking_analysis.csv"
selected.to_csv(output_file, index=False)

print("Total false positives:", len(false_positives))
print("Total false negatives:", len(false_negatives))
print("Total disagreements:", len(errors))

print("\nSelected misranked examples:")
print(selected.to_string(index=False))

print("\nSaved:", output_file)
