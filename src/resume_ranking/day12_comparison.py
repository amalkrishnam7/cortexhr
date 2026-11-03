
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
REPORT_DIR = ROOT / "reports" / "day12"

# Load before and after fairness results
before = pd.read_csv(REPORT_DIR / "before_gap_table.csv")
after = pd.read_csv(REPORT_DIR / "after_gap_table.csv")

# Load ranking quality results
quality = pd.read_csv(
    REPORT_DIR / "ranking_quality_summary.csv"
)

# Summarise fairness gaps
fairness = pd.DataFrame([
    {
        "stage": "Before",
        "average_gap": before["average_score_gap"].mean(),
        "maximum_gap": before["maximum_score_gap"].max()
    },
    {
        "stage": "After",
        "average_gap": after["average_score_gap"].mean(),
        "maximum_gap": after["maximum_score_gap"].max()
    }
])

fairness.to_csv(
    REPORT_DIR / "fairness_comparison.csv",
    index=False
)

# Save ranking quality comparison
ranking_comparison = pd.DataFrame([
    {
        "stage": "Before",
        "precision_at_5": 0.96,
        "recall_at_5": 0.505263,
        "ndcg_at_5": 0.972776
    },
    {
        "stage": "After",
        "precision_at_5": quality.loc[0, "average_precision_at_5"],
        "recall_at_5": quality.loc[0, "average_recall_at_5"],
        "ndcg_at_5": quality.loc[0, "average_ndcg_at_5"]
    }
])

ranking_comparison.to_csv(
    REPORT_DIR / "ranking_quality_comparison.csv",
    index=False
)

print("FAIRNESS COMPARISON")
print(fairness.to_string(index=False))

print("\nRANKING QUALITY COMPARISON")
print(ranking_comparison.to_string(index=False))

print("\nComparison evidence saved successfully.")
