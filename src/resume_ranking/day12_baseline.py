from pathlib import Path
import pandas as pd

# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

PAIRS_PATH = ROOT / "03_Data" / "csv" / "resume_bias_pairs.csv"
RANKINGS_PATH = ROOT / "reports" / "day11" / "resume_rankings.csv"
OUTPUT_DIR = ROOT / "reports" / "day12"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------
# 2. Load datasets
# --------------------------------------------------

pairs = pd.read_csv(PAIRS_PATH)
rankings = pd.read_csv(RANKINGS_PATH)

print("Twin pairs loaded:", len(pairs))
print("Ranking records loaded:", len(rankings))

# --------------------------------------------------
# 3. Prepare score data
# --------------------------------------------------

original_scores = rankings[
    ["resume_id", "job_id", "final_score"]
].rename(columns={
    "resume_id": "resume_id_original",
    "final_score": "original_score"
})

twin_scores = rankings[
    ["resume_id", "job_id", "final_score"]
].rename(columns={
    "resume_id": "resume_id_twin",
    "final_score": "twin_score"
})

# --------------------------------------------------
# 4. Match original and twin for the SAME job
# --------------------------------------------------

comparison = pairs.merge(
    original_scores,
    on="resume_id_original",
    how="left"
)

comparison = comparison.merge(
    twin_scores,
    on=["resume_id_twin", "job_id"],
    how="left"
)

# --------------------------------------------------
# 5. Validate comparisons
# --------------------------------------------------

if comparison["original_score"].isna().any():
    raise ValueError("Missing original resume scores.")

if comparison["twin_score"].isna().any():
    raise ValueError("Missing twin resume scores.")

expected = len(pairs) * rankings["job_id"].nunique()

if len(comparison) != expected:
    raise ValueError(
        f"Expected {expected} comparisons, got {len(comparison)}."
    )

print("Jobs compared per pair:", rankings["job_id"].nunique())
print("Total comparisons:", len(comparison))

# --------------------------------------------------
# 6. Calculate absolute score gaps
# --------------------------------------------------

comparison["absolute_score_gap"] = (
    comparison["original_score"] - comparison["twin_score"]
).abs()

comparison["expected_gap"] = comparison[
    "expected_score_difference"
]

# --------------------------------------------------
# 7. Save detailed comparison
# --------------------------------------------------

detail_columns = [
    "pair_id",
    "resume_id_original",
    "resume_id_twin",
    "attribute_changed",
    "job_id",
    "original_score",
    "twin_score",
    "absolute_score_gap",
    "expected_gap"
]

detail = comparison[detail_columns].copy()

detail.to_csv(
    OUTPUT_DIR / "baseline_twin_scores.csv",
    index=False
)

# --------------------------------------------------
# 8. Calculate average gap for each twin pair
# --------------------------------------------------

pair_summary = (
    comparison.groupby([
        "pair_id",
        "resume_id_original",
        "resume_id_twin",
        "attribute_changed"
    ])
    .agg(
        average_score_gap=("absolute_score_gap", "mean"),
        maximum_score_gap=("absolute_score_gap", "max"),
        jobs_compared=("job_id", "nunique"),
        expected_gap=("expected_gap", "first")
    )
    .reset_index()
)

pair_summary.to_csv(
    OUTPUT_DIR / "before_gap_table.csv",
    index=False
)

# --------------------------------------------------
# 9. Overall baseline results
# --------------------------------------------------

print("\n========== BASELINE FAIRNESS RESULTS ==========")

print("Twin pairs:", len(pairs))
print("Total comparisons:", len(comparison))

print(
    "Overall average gap:",
    round(comparison["absolute_score_gap"].mean(), 6)
)

print(
    "Average of pair-level gaps:",
    round(pair_summary["average_score_gap"].mean(), 6)
)

print(
    "Maximum gap:",
    round(comparison["absolute_score_gap"].max(), 6)
)

print(
    "Pairs with non-zero average gap:",
    (pair_summary["average_score_gap"] > 0).sum()
)

print("\nFirst 10 pair results:")
print(pair_summary.head(10).to_string(index=False))

print("\nSaved evidence:")
print(OUTPUT_DIR / "baseline_twin_scores.csv")
print(OUTPUT_DIR / "before_gap_table.csv")