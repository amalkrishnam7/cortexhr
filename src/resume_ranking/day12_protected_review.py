
from pathlib import Path
import pandas as pd

# Project paths
ROOT = Path(__file__).resolve().parents[2]

PAIRS_PATH = ROOT / "03_Data" / "csv" / "resume_bias_pairs.csv"
PROTECTED_PATH = ROOT / "04_Validation_Vault" / "unlock_CX-12_resume_protected_attrs.csv"
OUTPUT_DIR = ROOT / "reports" / "day12"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load datasets
pairs = pd.read_csv(PAIRS_PATH)
protected = pd.read_csv(PROTECTED_PATH)

# Prepare original resume attributes
original_attrs = protected.rename(columns={
    "resume_id": "resume_id_original",
    "inferred_gender": "original_gender",
    "college_tier": "original_college_tier"
})

# Prepare twin resume attributes
twin_attrs = protected.rename(columns={
    "resume_id": "resume_id_twin",
    "inferred_gender": "twin_gender",
    "college_tier": "twin_college_tier"
})

# Join protected attributes to twin pairs
review = pairs.merge(
    original_attrs,
    on="resume_id_original",
    how="left"
)

review = review.merge(
    twin_attrs,
    on="resume_id_twin",
    how="left"
)

# Validate that every resume was matched
if review[
    ["original_gender", "twin_gender",
     "original_college_tier", "twin_college_tier"]
].isna().any().any():
    raise ValueError("Some twin resumes have missing protected attributes.")

# Compare protected attributes
review["gender_changed"] = (
    review["original_gender"] != review["twin_gender"]
)

review["college_tier_changed"] = (
    review["original_college_tier"] != review["twin_college_tier"]
)

# Select output columns
columns = [
    "pair_id",
    "resume_id_original",
    "resume_id_twin",
    "attribute_changed",
    "original_gender",
    "twin_gender",
    "gender_changed",
    "original_college_tier",
    "twin_college_tier",
    "college_tier_changed"
]

review = review[columns]

# Save evidence
output_path = OUTPUT_DIR / "protected_attribute_review.csv"
review.to_csv(output_path, index=False)

# Display results
print("Twin pairs reviewed:", len(review))
print("\nGender changes:", review["gender_changed"].sum())
print("College tier changes:", review["college_tier_changed"].sum())

print("\nFirst 10 reviewed pairs:")
print(review.head(10).to_string(index=False))

print("\nProtected attribute review saved to:")
print(output_path)
