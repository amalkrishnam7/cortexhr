
import pandas as pd
from pathlib import Path
import math

RANKINGS_DIR = Path("reports/day11")
OUTPUT_DIR = Path("reports/day12")
DATA_DIR = Path("03_Data/csv")

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load model rankings and human review labels
rankings = pd.read_csv(RANKINGS_DIR / "resume_rankings.csv")
labels = pd.read_csv(DATA_DIR / "resume_job_labels.csv")

# Keep only resume-job pairs that have human labels
comparison = rankings.merge(
    labels,
    on=["resume_id", "job_id"],
    how="inner"
)

comparison = comparison.sort_values(
    ["job_id", "final_score"],
    ascending=[True, False]
).copy()

comparison["labelled_rank"] = (
    comparison.groupby("job_id")["final_score"]
    .rank(method="first", ascending=False)
    .astype(int)
)

print("Total model rankings:", len(rankings))
print("Human-labelled pairs:", len(labels))
print("Pairs used for evaluation:", len(comparison))

# Calculate NDCG@5 using human suitability scores
def calculate_ndcg_at_5(group):
    group = group.sort_values("final_score", ascending=False).head(5)

    actual_scores = group["human_suitability_score"].tolist()
    ideal_scores = sorted(
        actual_scores, reverse=True
    )

    dcg = sum(
        (2 ** score - 1) / math.log2(position + 2)
        for position, score in enumerate(actual_scores)
    )

    idcg = sum(
        (2 ** score - 1) / math.log2(position + 2)
        for position, score in enumerate(ideal_scores)
    )

    return dcg / idcg if idcg > 0 else 0


# Evaluate each job separately
job_results = []

for job_id, group in comparison.groupby("job_id"):

    # Rank only the candidates with human labels for this job
    group = group.sort_values(
        "final_score", ascending=False
    ).copy()

    group["labelled_rank"] = range(1, len(group) + 1)

    top5 = group.head(5)

    shortlist_hits = int(
        (top5["shortlist"] == "Y").sum()
    )

    precision_at_5 = (
        shortlist_hits / len(top5) if len(top5) > 0 else 0
    )

    ndcg_at_5 = calculate_ndcg_at_5(group)

    job_results.append({
        "job_id": job_id,
        "labelled_candidates": len(group),
        "top5_shortlist_hits": shortlist_hits,
        "precision_at_5": precision_at_5,
        "ndcg_at_5": ndcg_at_5
    })


# Save per-job evaluation
evaluation = pd.DataFrame(job_results)

evaluation.to_csv(
    OUTPUT_DIR / "ranking_quality_by_job.csv",
    index=False
)


# Calculate overall quality across jobs

total_shortlisted = int(
    (comparison["shortlist"] == "Y").sum()
)

total_hits = int(
    evaluation["top5_shortlist_hits"].sum()
)

total_top5_positions = int(
    evaluation["labelled_candidates"].clip(upper=5).sum()
)

overall = pd.DataFrame([{
    "jobs_evaluated": len(evaluation),
    "labelled_pairs_evaluated": len(comparison),
    "average_precision_at_5": evaluation["precision_at_5"].mean(),
    "average_recall_at_5": (
        total_hits / total_shortlisted
        if total_shortlisted else 0
    ),
    "average_ndcg_at_5": evaluation["ndcg_at_5"].mean(),
    "total_top5_shortlist_hits": total_hits,
    "total_human_shortlisted": total_shortlisted,
    "false_positives": int(
        ((comparison["labelled_rank"] <= 5) &
         (comparison["shortlist"] == "N")).sum()
    ) if "labelled_rank" in comparison.columns else 0
}])

# Save summary
overall.to_csv(
    OUTPUT_DIR / "ranking_quality_summary.csv",
    index=False
)

print("\nRanking quality by job:")
print(evaluation.to_string(index=False))

print("\nOverall ranking quality:")
print(overall.to_string(index=False))

print("\nSaved:")
print(OUTPUT_DIR / "ranking_quality_by_job.csv")
print(OUTPUT_DIR / "ranking_quality_summary.csv")
