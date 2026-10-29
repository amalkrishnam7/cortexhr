
from pathlib import Path
import re
import json

import joblib
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = PROJECT_ROOT / "03_Data" / "csv"
MODEL_DIR = PROJECT_ROOT / "models"
REPORT_DIR = PROJECT_ROOT / "reports" / "day9"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
REPORT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_PATH = DATA_DIR / "chatbot_nlu_training.csv"
TEST_PATH = DATA_DIR / "chatbot_test_set.csv"
FAQ_PATH = DATA_DIR / "hr_faq.csv"

MODEL_PATH = MODEL_DIR / "chatbot_intent.joblib"


# --------------------------------------------------
# 2. Clean text
# --------------------------------------------------

TYPO_CORRECTIONS = {
    "plesae": "please",
    "qucik": "quick",
    "bneefits": "benefits",
}

def clean_text(text):
    if pd.isna(text):
        return ""

    text = str(text).lower().strip()
    text = re.sub(r"\s+", " ", text)

    words = text.split()
    words = [TYPO_CORRECTIONS.get(word, word) for word in words]

    return " ".join(words)


# --------------------------------------------------
# 3. Load the actual datasets
# --------------------------------------------------

for path in [TRAIN_PATH, TEST_PATH, FAQ_PATH]:
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
faq_df = pd.read_csv(FAQ_PATH)

required_train = {"text", "intent"}
required_test = {"text", "expected_intent"}
required_faq = {"question", "answer", "category"}

if not required_train.issubset(train_df.columns):
    raise ValueError(
        f"Training data needs columns: {sorted(required_train)}"
    )

if not required_test.issubset(test_df.columns):
    raise ValueError(
        f"Test data needs columns: {sorted(required_test)}"
    )

if not required_faq.issubset(faq_df.columns):
    raise ValueError(
        f"FAQ data needs columns: {sorted(required_faq)}"
    )

train_df = train_df.dropna(subset=["text", "intent"]).copy()
test_df = test_df.dropna(subset=["text", "expected_intent"]).copy()
faq_df = faq_df.dropna(subset=["question", "answer", "category"]).copy()

train_df["clean_text"] = train_df["text"].map(clean_text)
test_df["clean_text"] = test_df["text"].map(clean_text)
faq_df["clean_question"] = faq_df["question"].map(clean_text)

train_df = train_df[train_df["clean_text"] != ""]
test_df = test_df[test_df["clean_text"] != ""]

X_train = train_df["clean_text"]
y_train = train_df["intent"].astype(str)

X_test = test_df["clean_text"]
y_test = test_df["expected_intent"].astype(str)

print("Training rows:", len(train_df))
print("Test rows:", len(test_df))
print("Number of training intents:", y_train.nunique())
print("FAQ entries:", len(faq_df))


# --------------------------------------------------
# 4. Train TF-IDF + Logistic Regression
# --------------------------------------------------

model = Pipeline([
    (
        "tfidf",
        TfidfVectorizer(
            ngram_range=(1, 2),
            strip_accents="unicode",
            sublinear_tf=True,
        ),
    ),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight=None,
            random_state=42,
        ),
    ),
])

model.fit(X_train, y_train)


# --------------------------------------------------
# 5. Evaluate on the separate test dataset
# --------------------------------------------------

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nTest accuracy: {accuracy:.4f}")
print(f"Test accuracy percentage: {accuracy * 100:.2f}%")

all_labels = sorted(set(y_test) | set(predictions))

report = classification_report(
    y_test,
    predictions,
    labels=all_labels,
    zero_division=0,
)

print("\nClassification report:")
print(report)

with open(
    REPORT_DIR / "classification_report.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write(f"Test rows: {len(y_test)}\n")
    file.write(f"Training rows: {len(y_train)}\n")
    file.write(f"Number of training intents: {y_train.nunique()}\n")
    file.write(f"Test accuracy: {accuracy:.4f}\n")
    file.write(f"Test accuracy percentage: {accuracy * 100:.2f}%\n\n")
    file.write(report)


# --------------------------------------------------
# 6. Save confusion matrix as CSV and PNG
# --------------------------------------------------

cm = confusion_matrix(
    y_test,
    predictions,
    labels=all_labels,
)

cm_df = pd.DataFrame(
    cm,
    index=all_labels,
    columns=all_labels,
)

cm_df.index.name = "Actual intent"
cm_df.to_csv(REPORT_DIR / "confusion_matrix.csv")

fig, ax = plt.subplots(figsize=(18, 15))
image = ax.imshow(cm, interpolation="nearest", aspect="auto")
fig.colorbar(image, ax=ax, label="Number of messages")

ax.set(
    title="Chatbot Intent Confusion Matrix",
    xlabel="Predicted intent",
    ylabel="Actual intent",
    xticks=range(len(all_labels)),
    yticks=range(len(all_labels)),
)

ax.set_xticklabels(all_labels, rotation=90, fontsize=7)
ax.set_yticklabels(all_labels, fontsize=7)

fig.tight_layout()
fig.savefig(
    REPORT_DIR / "confusion_matrix.png",
    dpi=180,
    bbox_inches="tight",
)
plt.close(fig)


# --------------------------------------------------
# 7. Find the most-confused intent pairs
# --------------------------------------------------

# Ignore correct predictions on the diagonal.
error_matrix = cm.copy()
for i in range(len(all_labels)):
    error_matrix[i, i] = 0

pairs = []

for i, actual in enumerate(all_labels):
    for j, predicted in enumerate(all_labels):
        if i != j and error_matrix[i, j] > 0:
            pairs.append(
                (int(error_matrix[i, j]), actual, predicted)
            )

pairs.sort(reverse=True)

with open(
    REPORT_DIR / "top_confused_intents.txt",
    "w",
    encoding="utf-8",
) as file:
    file.write("Most frequent actual -> predicted errors\n\n")

    if not pairs:
        file.write("No misclassified messages were found.\n")
    else:
        for count, actual, predicted in pairs[:20]:
            file.write(
                f"{actual} -> {predicted}: {count} message(s)\n"
            )

print("\nMost-confused intent pairs:")
for count, actual, predicted in pairs[:10]:
    print(f"{actual} -> {predicted}: {count}")


# --------------------------------------------------
# 8. Save misclassified examples for error review
# --------------------------------------------------

error_df = test_df[["text", "expected_intent"]].copy()
error_df["predicted_intent"] = predictions
error_df = error_df[
    error_df["expected_intent"].astype(str)
    != error_df["predicted_intent"].astype(str)
]

error_df.to_csv(
    REPORT_DIR / "misclassified_examples.csv",
    index=False,
)


# --------------------------------------------------
# 9. Configure approved FAQ category mapping
# --------------------------------------------------

# Only map intents to categories that match the FAQ content.
# Other intents will receive a safe fallback unless handled below.

INTENT_TO_FAQ_CATEGORY = {
    "hr_policy_leave": ["Leave"],
    "apply_leave_howto": ["Leave"],
    "leave_balance": ["Leave"],
    "holiday_list": ["Policy"],
    "working_hours": ["Working time"],
    "notice_period_policy": ["Exit"],
    "probation_policy": ["Policy"],
    "wfh_policy": ["Policy"],
    "reimbursement_policy": ["Expenses"],
    "insurance_benefits": ["Benefits"],
    "pf_info": ["Statutory"],
    "tax_declaration": ["Statutory"],
    "who_to_contact": ["Contacts"],
}

# Simple, safe replies for conversational intents.
DIRECT_REPLIES = {
    "greet": "Hello! How can I help you with your HR question today?",
    "thanks": "You're welcome! Let me know if you need help with another HR question.",
    "goodbye": "Goodbye! Have a nice day.",
    "help": (
        "I can help with supported HR questions. "
        "For a specific policy or personal HR issue, please contact HR."
    ),
    "out_of_scope": (
        "I can help with supported HR topics, but I may not be able "
        "to answer that request. Please contact HR for assistance."
    ),
    "chitchat": (
        "I'm here to help with HR-related questions. "
        "What would you like to know?"
    ),
}


# --------------------------------------------------
# 10. Save the model and FAQ data for the API
# --------------------------------------------------

artifact = {
    "model": model,
    "faq_records": faq_df[
        ["question", "answer", "category"]
    ].to_dict(orient="records"),
    "intent_to_faq_category": INTENT_TO_FAQ_CATEGORY,
    "direct_replies": DIRECT_REPLIES,
    "confidence_threshold": 0.55,
    "model_version": "chatbot-nlu-v1",
}

joblib.dump(artifact, MODEL_PATH)

print("\nModel saved to:", MODEL_PATH)
print("Reports saved to:", REPORT_DIR)
print("\nGenerated files:")
for path in sorted(REPORT_DIR.iterdir()):
    print("-", path.name)
