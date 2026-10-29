
from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[2]

KEYWORDS = [
    "chatbot_nlu_training",
    "chatbot_test_set",
    "hr_faq",
]


def load_table(path):
    """Load a supported tabular dataset."""
    suffix = path.suffix.lower()

    if suffix == ".csv":
        return pd.read_csv(path)

    if suffix in [".xlsx", ".xls"]:
        return pd.read_excel(path)

    if suffix == ".json":
        return pd.read_json(path)

    raise ValueError(f"Unsupported file format: {path.suffix}")


for keyword in KEYWORDS:
    matches = [
        path
        for path in PROJECT_ROOT.rglob("*")
        if path.is_file()
        and keyword in path.stem.lower()
        and path.suffix.lower() in [".csv", ".xlsx", ".xls", ".json"]
        and ".venv" not in path.parts
    ]

    print("\n" + "=" * 60)
    print("SEARCH:", keyword)

    if not matches:
        print("No matching file found.")
        continue

    for path in matches:
        print("\nFILE:", path.relative_to(PROJECT_ROOT))

        try:
            df = load_table(path)
            print("Shape:", df.shape)
            print("Columns:", df.columns.tolist())
            print("\nFirst 5 rows:")
            print(df.head().to_string(index=False))

            if keyword == "chatbot_nlu_training":
                print("\nNumber of unique values per column:")
                print(df.nunique(dropna=True).to_string())

        except Exception as exc:
            print("Could not read file:", exc)
