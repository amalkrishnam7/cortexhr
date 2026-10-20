import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from features import prepare_features, build_pipeline

# Load prepared features and target
X, y = prepare_features()

print("Raw feature shape:", X.shape)
print("Target shape:", y.shape)
print("Target distribution:")
print(y.value_counts())

# Split before fitting any preprocessing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# Fit preprocessing on training data only
pipeline = build_pipeline(X_train)
pipeline.fit(X_train)

# Transform three held-out test rows
sample = X_test.head(3)
transformed = pipeline.transform(sample)

assert transformed.shape[0] == 3

# Convert sparse output to a dense NumPy array if necessary
if hasattr(transformed, "toarray"):
    transformed_check = transformed.toarray()
else:
    transformed_check = np.asarray(transformed)

assert np.issubdtype(transformed_check.dtype, np.number)
assert np.isfinite(transformed_check).all()

print("\nThree-row test passed.")
print("Input rows:", len(sample))
print("Transformed shape:", transformed.shape)
print(
    "All transformed values finite:",
    np.isfinite(transformed_check).all()
)

# Save test evidence
from pathlib import Path

report_dir = Path("reports/day2")
report_dir.mkdir(parents=True, exist_ok=True)

pd.DataFrame(
    {
        "check": [
            "Three-row transformation",
            "All transformed values finite",
            "Training-only pipeline fitting",
        ],
        "passed": [True, True, True],
        "details": [
            f"{len(sample)} rows transformed",
            str(bool(np.isfinite(transformed_check).all())),
            "Pipeline fitted on X_train only",
        ],
    }
).to_csv(report_dir / "pipeline_test_results.csv", index=False)

print("Evidence saved to reports/day2/pipeline_test_results.csv")