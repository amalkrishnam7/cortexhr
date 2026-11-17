
from pathlib import Path
import joblib

ROOT = Path(__file__).resolve().parents[2]

artifacts = {
    "attrition": ROOT / "models/attrition-v2/attrition_v2_pipeline.joblib",
    "payband": ROOT / "reports/day15/fair_pay_gradient_boosting.joblib",
    "attendance": ROOT / "models/attendance_detector.joblib",
    "payroll": ROOT / "models/payroll_detector.joblib",
    "chatbot": ROOT / "models/chatbot_intent.joblib",
}

for name, path in artifacts.items():
    print("\n" + "=" * 60)
    print("MODEL:", name)
    print("PATH:", path)

    if not path.exists():
        print("MISSING")
        continue

    try:
        model = joblib.load(path)

        print("TYPE:", type(model))

        if hasattr(model, "feature_names_in_"):
            print("FEATURES:")
            print(list(model.feature_names_in_))

        if hasattr(model, "n_features_in_"):
            print("FEATURE COUNT:", model.n_features_in_)

        if hasattr(model, "named_steps"):
            print("PIPELINE STEPS:", list(model.named_steps.keys()))

        if isinstance(model, dict):
            print("DICTIONARY KEYS:", list(model.keys()))

        print("LOAD: SUCCESS")

    except Exception as exc:
        print("LOAD ERROR:", repr(exc))

print("\nInspection completed.")
