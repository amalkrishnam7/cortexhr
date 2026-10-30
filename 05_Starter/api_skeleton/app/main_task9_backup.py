
from contextlib import asynccontextmanager
from pathlib import Path
import math
import re
import sys

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Find the CortexHR project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.reason_codes import attendance_reason, payroll_reason


# ---------- Request and response schemas ----------

class RiskOut(BaseModel):
    employee_id: str
    risk_score_12m: float = Field(ge=0, le=1)
    risk_band: str
    top_reason_1: str
    top_reason_2: str
    top_reason_3: str
    model_version: str


class AttendanceIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    employee_id: str = Field(min_length=1, max_length=100)
    scheduled_days: int = Field(ge=0)
    present_days: int = Field(ge=0)
    wfh_days: int = Field(default=0, ge=0)
    half_days_unpaid: int = Field(default=0, ge=0)
    paid_leave_days: int = Field(default=0, ge=0)
    unpaid_absence_days: int = Field(default=0, ge=0)
    longest_unpaid_streak_days: int = Field(default=0, ge=0)
    late_arrivals: int = Field(default=0, ge=0)
    avg_hours_worked: float = Field(ge=0, le=24)
    overtime_hours: float = Field(default=0, ge=0)
    attendance_rate: float = Field(ge=0, le=1)


class PayrollIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    employee_id: str = Field(min_length=1, max_length=100)
    record_id: str = Field(min_length=1, max_length=100)
    period: str = Field(min_length=1, max_length=30)
    features: dict[str, float] = Field(min_length=1)

    @field_validator("features")
    @classmethod
    def validate_finite_features(cls, values):
        for name, value in values.items():
            if not name.strip() or not math.isfinite(value):
                raise ValueError(
                    "Feature names must be non-empty and values finite."
                )
        return values


class PayrollBatchIn(BaseModel):
    records: list[PayrollIn] = Field(min_length=1, max_length=100)


class AnomalyOut(BaseModel):
    anomaly_score: float
    flagged: bool
    reason_code: str
    reason_text: str
    money_at_risk: float | None = None
    model_version: str


class ChatIn(BaseModel):
    message: str
    session_id: str
    user_role: str = "EMPLOYEE"


class ChatOut(BaseModel):
    intent: str
    reply: str
    slots: dict = {}


# ---------- Load models once at application startup ----------

@asynccontextmanager
async def lifespan(app: FastAPI):
    attendance_path = MODEL_DIR / "attendance_detector.joblib"
    payroll_path = MODEL_DIR / "payroll_detector.joblib"

    if not attendance_path.exists():
        raise RuntimeError(f"Missing model file: {attendance_path}")

    if not payroll_path.exists():
        raise RuntimeError(f"Missing model file: {payroll_path}")

    app.state.attendance_artifact = joblib.load(attendance_path)
    app.state.payroll_artifact = joblib.load(payroll_path)

# Load the Task 9 chatbot model.
    chatbot_path = MODEL_DIR / "chatbot_intent.joblib"

    if not chatbot_path.exists():
        raise RuntimeError(f"Missing model file: {chatbot_path}")

    app.state.chatbot_artifact = joblib.load(chatbot_path)

    yield


app = FastAPI(
    title="CortexHR API",
    version="0.1.0",
    lifespan=lifespan,
)


# ---------- Health endpoint ----------

@app.get("/v1/health")
def health():
    return {"status": "ok", "service": "cortexhr"}


# ---------- Shared model-scoring function ----------

def score_features(features, artifact, reason_function):
    columns = artifact["feature_columns"]

    missing = [column for column in columns if column not in features]

    if missing:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "Required model features are missing.",
                "missing_features": missing,
            },
        )

    X = pd.DataFrame(
        [[features[column] for column in columns]],
        columns=columns,
    )

    X_clean = artifact["imputer"].transform(X)
    model = artifact["model"]

    prediction = int(model.predict(X_clean)[0])
    flagged = prediction == -1

    anomaly_score = float(-model.decision_function(X_clean)[0])

    if flagged:
        reason_code, reason_text = reason_function(features)
    else:
        reason_code = "NO_ANOMALY"
        reason_text = "The detector did not flag this record."

    return AnomalyOut(
        anomaly_score=anomaly_score,
        flagged=flagged,
        reason_code=reason_code,
        reason_text=reason_text,
        money_at_risk=None,
        model_version=artifact["model_version"],
    )


# ---------- Attendance anomaly endpoint ----------

@app.post("/v1/anomaly/attendance", response_model=AnomalyOut)
def anomaly_attendance(row: AttendanceIn):
    features = row.model_dump(exclude={"employee_id"})

    return score_features(
        features,
        app.state.attendance_artifact,
        attendance_reason,
    )


# ---------- Payroll anomaly endpoint ----------

@app.post("/v1/anomaly/payroll", response_model=AnomalyOut)
def anomaly_payroll(row: PayrollIn):
    return score_features(
        row.features,
        app.state.payroll_artifact,
        payroll_reason,
    )


# ---------- Batch payroll endpoint: maximum 100 records ----------

@app.post("/v1/anomaly/payroll/batch")
def anomaly_payroll_batch(batch: PayrollBatchIn):
    results = [
        anomaly_payroll(row).model_dump()
        for row in batch.records
    ]

    return {
        "count": len(results),
        "results": results,
    }

# ---------- Task 9: Chatbot helpers ----------

CHAT_FALLBACK = (
    "I'm not confident enough to answer that safely. "
    "Please rephrase your question or contact HR for assistance."
)

# These intents can be answered using the approved FAQ dataset.
# Personal account information is deliberately excluded.
SAFE_FAQ_CATEGORIES = {
    "hr_policy_leave": ["Leave"],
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

DIRECT_REPLIES = {
    "greet": "Hello! How can I help you with your HR question today?",
    "thanks": "You're welcome! Let me know if you need help with another HR question.",
    "goodbye": "Goodbye! Have a nice day.",
    "help": (
        "I can help with supported HR policies, working hours, benefits, "
        "and other general HR questions."
    ),
    "out_of_scope": (
        "I can help with supported HR topics. Please contact HR for "
        "requests outside my supported services."
    ),
    "chitchat": (
        "I'm here to help with HR-related questions. What would you like to know?"
    ),
}


def clean_chat_text(value: str) -> str:
    """Normalize whitespace and letter case before prediction."""
    return re.sub(r"\s+", " ", value.strip().lower())


def retrieve_faq_answer(message: str, faq_records: list, categories: list):
    """Find a sufficiently similar approved FAQ in an allowed category."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    candidates = [
        faq for faq in faq_records
        if faq.get("category") in categories
        and faq.get("question")
        and faq.get("answer")
    ]

    if not candidates:
        return None

    questions = [faq["question"] for faq in candidates]

    vectorizer = TfidfVectorizer(
        lowercase=True,
        strip_accents="unicode",
        ngram_range=(1, 2),
    )

    try:
        matrix = vectorizer.fit_transform(questions + [message])
    except ValueError:
        return None

    similarities = cosine_similarity(
        matrix[-1],
        matrix[:-1],
    )[0]

    best_index = int(similarities.argmax())
    best_score = float(similarities[best_index])

    # Do not return an FAQ unless the question is a reasonable match.
    if best_score < 0.15:
        return None

    return candidates[best_index]["answer"]


def handle_chat_message(message: str, artifact: dict):
    """Classify a message and return a safe reply."""
    cleaned = clean_chat_text(message)

    if not cleaned:
        return {
            "intent": "fallback",
            "reply": CHAT_FALLBACK,
            "slots": {},
        }

    # Handle exact greetings before ML confidence checking.
    if cleaned in {"hello", "hi", "hey", "hello there", "hi there"}:
        return {
            "intent": "greet",
            "reply": DIRECT_REPLIES["greet"],
            "slots": {"confidence": 1.0},
        }

    if cleaned in {"thanks", "thank you", "thanks a lot"}:
        return {
            "intent": "thanks",
            "reply": DIRECT_REPLIES["thanks"],
            "slots": {"confidence": 1.0},
        }

    if cleaned in {"bye", "goodbye", "see you"}:
        return {
            "intent": "goodbye",
            "reply": DIRECT_REPLIES["goodbye"],
            "slots": {"confidence": 1.0},
        }

    model = artifact["model"]
    threshold = float(artifact.get("confidence_threshold", 0.55))

    probabilities = model.predict_proba([cleaned])[0]
    classes = model.named_steps["classifier"].classes_

    best_index = int(probabilities.argmax())
    intent = str(classes[best_index])
    confidence = float(probabilities[best_index])

    # Low-confidence predictions should never be treated as reliable.
    faq_intents = set(SAFE_FAQ_CATEGORIES)

    effective_threshold = threshold

    if intent in faq_intents:
        effective_threshold = 0.50

    if confidence < effective_threshold:
        return {
            "intent": "fallback",
            "reply": CHAT_FALLBACK,
            "slots": {"confidence": round(confidence, 4)},
        }

    # Handle simple conversational intents directly.
    if intent in DIRECT_REPLIES:
        return {
            "intent": intent,
            "reply": DIRECT_REPLIES[intent],
            "slots": {"confidence": round(confidence, 4)},
        }

    # Personal or service-dependent requests must not receive guessed answers.
    restricted_intents = {
        "leave_balance",
        "leave_request_status",
        "attendance_summary",
        "attrition_risk_query",
        "headcount_forecast",
        "my_department",
        "my_manager",
        "payroll_flags",
        "payslip_date",
        "payslip_status",
        "salary_band_query",
        "salary_of_other",
        "team_members",
        "unusual_attendance",
        "resume_score_request",
    }

    if intent in restricted_intents:
        return {
            "intent": intent,
            "reply": (
                "This request may require employee-specific information or an "
                "authorized HR service. Please use the approved HR system or "
                "contact HR. I won't guess personal or confidential details."
            ),
            "slots": {"confidence": round(confidence, 4)},
        }

    # Answer general policy questions only from an approved FAQ match.
    categories = SAFE_FAQ_CATEGORIES.get(intent, [])

    if categories:
        answer = retrieve_faq_answer(
            cleaned,
            artifact.get("faq_records", []),
            categories,
        )

        if answer:
            return {
                "intent": intent,
                "reply": answer,
                "slots": {"confidence": round(confidence, 4)},
            }

    # Includes intents with no implemented service or suitable FAQ match.
    return {
        "intent": intent,
        "reply": CHAT_FALLBACK,
        "slots": {"confidence": round(confidence, 4)},
    }

# ---------- Existing future-task endpoints ----------

@app.get("/v1/attrition/risk/{employee_id}", response_model=RiskOut)
def attrition(employee_id: str):
    raise HTTPException(
        status_code=501,
        detail="CX-14: load your saved model and explain the score",
    )


@app.post("/v1/chat", response_model=ChatOut)
def chat(msg: ChatIn):
    result = handle_chat_message(
        msg.message,
        app.state.chatbot_artifact,
    )

    return ChatOut(
        intent=result["intent"],
        reply=result["reply"],
        slots=result["slots"],
    )
