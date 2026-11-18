import os
import json
from contextlib import asynccontextmanager
from pathlib import Path
import math
from pydoc import text
import re
import sys
import calendar
from datetime import date
from unittest import result

import joblib   
import pandas as pd
from fastapi import FastAPI, HTTPException, Header
from fastapi.responses import HTMLResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, field_validator

# Find the CortexHR project root.
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = PROJECT_ROOT / "models"

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.reason_codes import attendance_reason, payroll_reason
from app.services.resume_ranking import ResumeRankingService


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

class ResumeRankIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(min_length=1, max_length=50)
    top_k: int = Field(default=10, ge=1, le=50)


class ResumeRankOut(BaseModel):
    resume_id: str
    job_id: str
    job_title: str
    tfidf_similarity: float
    required_skill_coverage: float
    nice_skill_coverage: float
    skill_overlap: float
    matched_required_skills: list[str]
    missing_required_skills: list[str]
    matched_nice_skills: list[str]
    experience_years: float | None
    final_score: float
    rank: int    

class ForecastOut(BaseModel):
    forecast_id: str
    metric: str
    department_id: str
    forecast_month: str
    forecast_value: float
    lower_80: float
    upper_80: float
    method: str
    trained_through: str
    model_version: str

class PayBandIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hire_id: str = Field(min_length=1, max_length=100)
    role_id: str = Field(min_length=1, max_length=50)
    job_level: int = Field(ge=1)
    band_min_2026: float = Field(gt=0)
    band_mid_2026: float = Field(gt=0)
    band_max_2026: float = Field(gt=0)
    prior_experience_years: float = Field(ge=0)
    skills_count: int = Field(ge=0)
    market_index: float = Field(ge=0)
    work_location: str = Field(min_length=1, max_length=100)
    department_id: str = Field(min_length=1, max_length=50)

    @field_validator("band_mid_2026")
    @classmethod
    def validate_band_midpoint(cls, value, info):
        minimum = info.data.get("band_min_2026")
        if minimum is not None and value < minimum:
            raise ValueError("Band midpoint cannot be below minimum.")
        return value

    @field_validator("band_max_2026")
    @classmethod
    def validate_band_maximum(cls, value, info):
        minimum = info.data.get("band_min_2026")
        midpoint = info.data.get("band_mid_2026")

        if minimum is not None and value < minimum:
            raise ValueError("Band maximum cannot be below minimum.")

        if midpoint is not None and value < midpoint:
            raise ValueError("Band maximum cannot be below midpoint.")

        return value


class PayBandOut(BaseModel):
    hire_id: str
    raw_model_prediction: float
    recommended_low: int
    recommended_mid: int
    recommended_high: int
    model_version: str
    review_required: bool
    note: str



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
        # Load the Task 14 attrition model and verified explanations.
    attrition_model_path = (
        MODEL_DIR
        / "attrition-v2"
        / "attrition_v2_pipeline.joblib"
    )

    attrition_explanations_path = (
        PROJECT_ROOT
        / "reports"
        / "day14"
        / "attrition_risk_explanations.csv"
    )

    if not attrition_model_path.exists():
        raise RuntimeError(
            f"Missing attrition model: {attrition_model_path}"
        )

    if not attrition_explanations_path.exists():
        raise RuntimeError(
            f"Missing attrition explanations: "
            f"{attrition_explanations_path}"
        )

    app.state.attrition_artifact = joblib.load(
        attrition_model_path
    )

    app.state.attrition_explanations = pd.read_csv(
        attrition_explanations_path
    )

    required_columns = {
        "employee_id",
        "risk_score_12m",
        "risk_band",
        "top_reason_1",
        "top_reason_2",
        "top_reason_3",
        "model_version",
    }

    missing_columns = (
        required_columns
        - set(app.state.attrition_explanations.columns)
    )

    if missing_columns:
        raise RuntimeError(
            f"Attrition explanation columns missing: "
            f"{sorted(missing_columns)}"
        )

    if app.state.attrition_explanations["employee_id"].duplicated().any():
        raise RuntimeError(
            "Duplicate employee IDs in attrition explanations."
        )

        # Load the Task 15 fair pay-band model.
    pay_band_model_path = (
        PROJECT_ROOT
        / "reports"
        / "day15"
        / "fair_pay_gradient_boosting.joblib"
    )

    if not pay_band_model_path.exists():
        raise RuntimeError(
            f"Missing pay-band model: {pay_band_model_path}"
        )

    app.state.pay_band_artifact = joblib.load(
        pay_band_model_path
    )

    expected_pay_band_features = [
        "role_id",
        "job_level",
        "band_min_2026",
        "band_mid_2026",
        "band_max_2026",
        "prior_experience_years",
        "skills_count",
        "market_index",
        "work_location",
        "department_id",
    ]

    actual_pay_band_features = list(
        app.state.pay_band_artifact.feature_names_in_
    )

    if actual_pay_band_features != expected_pay_band_features:
        raise RuntimeError(
            "Pay-band model feature mismatch."
        )

    print("Pay-band model loaded successfully.")

        # Load the resume-ranking service once at startup.
    try:
        app.state.resume_ranking_service = ResumeRankingService()
        print(
            "Resume-ranking service loaded successfully. "
            f"Resumes: {len(app.state.resume_ranking_service.resumes)}, "
            f"Jobs: {len(app.state.resume_ranking_service.jobs)}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load resume-ranking service: {exc}"
        ) from exc

    # Load the Task 16 forecast service once at startup.
    try:
        from app.services.forecast_service import ForecastService

        app.state.forecast_service = ForecastService()

        print(
            "Forecast service loaded successfully. "
            f"Records: {len(app.state.forecast_service.forecasts)}, "
            f"Model: {app.state.forecast_service.metadata['model_version']}"
        )
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load forecast service: {exc}"
        ) from exc

    yield


app = FastAPI(
    title="CortexHR API",
    version="0.1.0",
    lifespan=lifespan,
)

@app.get("/demo", response_class=HTMLResponse)
def demo_page():
    html_path = Path(__file__).parent / "templates" / "index.html"

    return HTMLResponse(
        content=html_path.read_text(encoding="utf-8")
    )
# ---------- Task 10: Session memory ----------

MOCK_HR_URL = os.getenv(
    "MOCK_HR_URL",
    "http://127.0.0.1:9000"
).rstrip("/")

# Demo-only in-memory conversation store.
# Each session remembers its previous intent and extracted slots.
SESSION_STORE = {}



# ---------- Task 10: Authentication and permissions ----------

def authenticate_demo_user(employee_id: str):
    """Verify the demo user and retrieve their actual role."""
    try:
        response = httpx.get(
            f"{MOCK_HR_URL}/api/v1/auth/me",
            headers={"X-Demo-User": employee_id},
            timeout=5.0,
        )
        response.raise_for_status()
        return response.json()

    except httpx.HTTPStatusError as exc:
        if exc.response.status_code == 401:
            raise HTTPException(
                status_code=401,
                detail="Invalid demo user. Please provide a valid X-Demo-User."
            )
        raise HTTPException(
            status_code=502,
            detail="Authentication service returned an error."
        )

    except httpx.RequestError:
        raise HTTPException(
            status_code=503,
            detail="Mock HR authentication service is unavailable."
        )


def check_intent_permission(intent: str, role: str):
    """Check the role allowed for an intent in chatbot_responses.csv."""

    if intent == "salary_of_other":
        return False

    config_path = (
        PROJECT_ROOT / "03_Data" / "csv" / "chatbot_responses.csv"
    )

    if not config_path.exists():
        raise HTTPException(
            status_code=500,
            detail="Chatbot permission configuration is missing."
        )

    config = pd.read_csv(config_path)

    matching = config[config["intent"] == intent]

    if matching.empty:
        return False

    allowed_roles = str(
        matching.iloc[0]["allowed_roles"]
    ).upper()

    if allowed_roles == "ALL":
        return True

    permitted = {
        item.strip()
        for item in allowed_roles.split(",")
    }

    return role.upper() in permitted


@app.get("/v1/chat/auth-test")
def chat_auth_test(x_demo_user: str = Header(...)):
    user = authenticate_demo_user(x_demo_user)

    return {
        "employee_id": user["employee_id"],
        "role": user["role"],
        "employee_access": check_intent_permission(
            "leave_balance", user["role"]
        ),
        "hr_access": check_intent_permission(
            "attrition_risk_query", user["role"]
        ),
        "salary_of_other_allowed": check_intent_permission(
            "salary_of_other", user["role"]
        ),
    }


# ---------- Task 10: Mock HR service integration ----------

def call_mock_hr_service(intent: str, employee_id: str, slots: dict):
    """Call only the supported mock HR endpoints."""

    headers = {"X-Demo-User": employee_id}
    month = slots.get("month")

    try:
        if intent == "leave_balance":
            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/leave/balance",
                params={"employee": "me"},
                headers=headers,
                timeout=5.0,
            )

        elif intent == "leave_request_status":
            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/leave/requests",
                params={"employee": "me", "limit": 1},
                headers=headers,
                timeout=5.0,
            )

        elif intent == "payslip_status":
            if not month:
                return {
                    "status": "needs_clarification",
                    "reply": "Which month would you like to check your payslip for? Please provide a month and year, such as September 2026."
                }

            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/payslips/me/{month}",
                headers=headers,
                timeout=5.0,
            )

        elif intent == "attendance_summary":
            if not month:
                return {
                    "status": "needs_clarification",
                    "reply": "Which month would you like to see your attendance for?"
                }

            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/attendance/summary",
                params={"employee": "me", "month": month},
                headers=headers,
                timeout=5.0,
            )

        elif intent in {"my_manager", "my_department"}:
            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/employees/me",
                headers=headers,
                timeout=5.0,
            )

        elif intent == "team_members":
            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/employees/me/team",
                headers=headers,
                timeout=5.0,
            )

        elif intent == "holiday_list":
            response = httpx.get(
                f"{MOCK_HR_URL}/api/v1/holidays",
                timeout=5.0,
            )

        else:
            return {
                "status": "unsupported",
                "reply": "This HR service is not currently available in the mock system."
            }

        if response.status_code == 404:
            return {
                "status": "not_found",
                "reply": "No matching HR record was found for that request."
            }

        response.raise_for_status()

        return {
            "status": "success",
            "data": response.json(),
        }

    except httpx.HTTPStatusError:
        return {
            "status": "error",
            "reply": "The HR service could not process your request."
        }

    except httpx.RequestError:
        return {
            "status": "unavailable",
            "reply": "The mock HR service is currently unavailable. Please try again later."
        }


# ---------- Task 10: Format HR service responses ----------

def format_hr_reply(intent: str, result: dict, slots: dict):
    status = result.get("status")

    if status != "success":
        return result.get(
            "reply",
            "I could not retrieve the requested HR information."
        )

    data = result.get("data")

    
    if intent == "leave_balance":
        leave_type = slots.get("leave_type")

        balance_fields = {
            "CL": "cl_balance",
            "SL": "sl_balance",
            "EL": "el_balance",
        }

        if leave_type in balance_fields:
            field = balance_fields[leave_type]
            value = data.get(field)

            if value is not None:
                return (
                    f"Your {leave_type} leave balance is "
                    f"{value} days."
                )

        return (
            f"Your leave balances are: "
            f"CL: {data.get('cl_balance', 'N/A')} days, "
            f"SL: {data.get('sl_balance', 'N/A')} days, "
            f"EL: {data.get('el_balance', 'N/A')} days."
        )


    if intent == "payslip_status":
        return (
            f"Your payslip for {slots.get('month')} is available. "
            f"Net pay: {data.get('net_pay', 'N/A')}. "
            f"Gross pay: {data.get('gross_pay', 'N/A')}."
        )

    if intent == "attendance_summary":
        return (
            f"Attendance summary for {slots.get('month')}: "
            f"{data.get('present_days', 'N/A')} present days out of "
            f"{data.get('scheduled_days', 'N/A')} scheduled days. "
            f"Attendance rate: "
            f"{data.get('attendance_rate', 'N/A')}."
        )

    if intent == "my_manager":
        return (
            f"Your manager's employee ID is "
            f"{data.get('manager_id', 'not available')}."
        )

    if intent == "my_department":
        return (
            f"Your department ID is "
            f"{data.get('department_id', 'not available')}."
        )

    if intent == "team_members":
        if not data:
            return "There are no team members listed under your account."

        names = [
            item.get("full_name", "Unknown")
            for item in data
        ]
        return "Your team members are: " + ", ".join(names)

    if intent == "leave_request_status":
        if not data:
            return "You do not have any leave requests recorded."

        return "Your latest leave request: " + str(data[0])

    if intent == "holiday_list":
        return "Available holiday records: " + str(data)

    return str(data)

# ---------- Health endpoint ----------

@app.get("/v1/health")
def health():
    return {"status": "ok", "service": "cortexhr"}


# ---------- Task 18: Monitoring status endpoint ----------

@app.get("/v1/monitoring")
def get_monitoring_status():
    status_path = (
        PROJECT_ROOT
        / "reports"
        / "day18"
        / "monitoring_status.json"
    )

    if not status_path.exists():
        raise HTTPException(
            status_code=503,
            detail="Monitoring report is not available yet."
        )

    try:
        with status_path.open("r", encoding="utf-8") as file:
            monitoring_data = json.load(file)

        return monitoring_data

    except (json.JSONDecodeError, OSError):
        raise HTTPException(
            status_code=500,
            detail="Unable to read the monitoring report."
        )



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
    "apply_leave_howto": ["Leave"],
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


# ---------- Task 10: Slot extraction ----------

MONTH_NAMES = {
    name.lower(): number
    for number, name in enumerate(calendar.month_name)
    if name
}

MONTH_ABBREVIATIONS = {
    name.lower(): number
    for number, name in enumerate(calendar.month_abbr)
    if name
}


def extract_month(text: str, previous_slots: dict | None = None):
    """
    Extract a month from a message.

    Supports:
    - October 2026
    - Oct 2026
    - 2026-09
    - last month
    - this month
    - follow-ups using previously stored context
    """
    cleaned = text.lower()
    previous_slots = previous_slots or {}

    today = date.today()

    if "last month" in cleaned or "previous month" in cleaned:
        year = today.year
        month = today.month - 1

        if month == 0:
            month = 12
            year -= 1

        return f"{year}-{month:02d}"

    if "this month" in cleaned or "current month" in cleaned:
        return f"{today.year}-{today.month:02d}"

    iso_match = re.search(r"\b(20\d{2})-(0[1-9]|1[0-2])\b", cleaned)

    if iso_match:
        return f"{iso_match.group(1)}-{iso_match.group(2)}"

    month_match = re.search(
        r"\b(" + "|".join(
            sorted(
                list(MONTH_NAMES) + list(MONTH_ABBREVIATIONS),
                key=len,
                reverse=True
            )
        ) + r")\b(?:\s+(20\d{2}))?",
        cleaned
    )

    if month_match:
        month_text = month_match.group(1)
        year = int(month_match.group(2)) if month_match.group(2) else today.year

        month_number = (
            MONTH_NAMES.get(month_text)
            or MONTH_ABBREVIATIONS.get(month_text)
        )

        return f"{year}-{month_number:02d}"

    # Keep the previously extracted month if this is a follow-up.
    return previous_slots.get("month")


def extract_leave_type(text: str, previous_slots: dict | None = None):
    cleaned = text.lower()

    leave_types = {
        "casual": "CL",
        "casual leave": "CL",
        "cl": "CL",
        "sick": "SL",
        "sick leave": "SL",
        "sl": "SL",
        "earned": "EL",
        "earned leave": "EL",
        "el": "EL",
    }

    for phrase, code in sorted(
        leave_types.items(),
        key=lambda item: len(item[0]),
        reverse=True
    ):
        if re.search(r"\b" + re.escape(phrase) + r"\b", cleaned):
            return code

    previous_slots = previous_slots or {}
    return previous_slots.get("leave_type")


def extract_employee_name(text: str):
    """
    Extract a possible person name from a message.

    This only extracts a name. It does not decide which employee
    is correct. Duplicate names must be clarified before lookup.
    """
    patterns = [
        r"\b(?:what is|show|find|lookup|check)\s+"
        r"(?:the\s+)?(?:salary|details|record)\s+"
        r"(?:of|for)\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)",

        r"\b(?:for|of)\s+"
        r"([A-Z][a-z]+(?:\s+[A-Z][a-z]+)+)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text)

        if match:
            return match.group(1).strip()

    return None


# ---------- Task 10: Duplicate employee name handling ----------

def find_employee_matches(employee_name: str):
    """Find matching employee records without guessing identity."""

    employees_path = (
        PROJECT_ROOT
        / "05_Starter"
        / "mock_services"
        / "mock_data"
        / "employees.csv"
    )

    employees = pd.read_csv(employees_path)

    matches = employees[
        employees["full_name"].str.strip().str.casefold()
        == employee_name.strip().casefold()
    ]

    return matches


def check_duplicate_employee_name(employee_name: str):
    matches = find_employee_matches(employee_name)

    if len(matches) > 1:
        return {
            "ambiguous": True,
            "count": len(matches),
            "reply": (
                f"I found {len(matches)} employees named "
                f"{employee_name}. To avoid selecting the wrong person, "
                "please provide their unique employee ID or another "
                "approved identifier. I won't guess."
            ),
        }

    if len(matches) == 0:
        return {
            "ambiguous": False,
            "count": 0,
            "reply": "I could not find an employee with that exact name.",
        }

    return {
        "ambiguous": False,
        "count": 1,
        "reply": None,
    }


def extract_department(text: str, previous_slots: dict | None = None):
    departments = [
        "Sales",
        "Engineering",
        "Support",
        "HR",
        "Finance",
        "Marketing",
        "Operations",
        "Data",
    ]

    for department in departments:
        if re.search(
            r"\b" + re.escape(department) + r"\b",
            text,
            re.IGNORECASE
        ):
            return department

    previous_slots = previous_slots or {}
    return previous_slots.get("department")


def extract_slots(text: str, previous_slots: dict | None = None):
    previous_slots = previous_slots or {}

    slots = dict(previous_slots)

    month = extract_month(text, previous_slots)
    leave_type = extract_leave_type(text, previous_slots)
    employee_name = extract_employee_name(text)
    department = extract_department(text, previous_slots)

    if month:
        slots["month"] = month

    if leave_type:
        slots["leave_type"] = leave_type

    if employee_name:
        slots["employee_name"] = employee_name

    if department:
        slots["department"] = department

    return slots

# ---------- Existing future-task endpoints ----------


@app.get("/v1/attrition/risk/{employee_id}", response_model=RiskOut)
def attrition(
    employee_id: str,
    x_demo_user: str = Header(...),
):
    """
    Return the verified Task 14 attrition-risk snapshot.

    Employees can access only their own record.
    HR and ADMIN users can access other employee records.
    """
    # Authenticate the requesting user.
    user = authenticate_demo_user(x_demo_user)

    requester_id = user["employee_id"]
    role = user["role"].upper()

    # Enforce employee self-access and HR/ADMIN permissions.
    if requester_id != employee_id:
        if not check_intent_permission("attrition_risk_query", role):
            raise HTTPException(
                status_code=403,
                detail="You are not authorized to access this employee's attrition risk.",
            )

    # Retrieve the employee's existing Task 14 explanation.
    records = app.state.attrition_explanations

    matching = records[
        records["employee_id"].astype(str) == employee_id
    ]

    if matching.empty:
        raise HTTPException(
            status_code=404,
            detail="No attrition risk record found for this employee.",
        )

    record = matching.iloc[0]

    return RiskOut(
        employee_id=str(record["employee_id"]),
        risk_score_12m=float(record["risk_score_12m"]),
        risk_band=str(record["risk_band"]),
        top_reason_1=str(record["top_reason_1"]),
        top_reason_2=str(record["top_reason_2"]),
        top_reason_3=str(record["top_reason_3"]),
        model_version=str(record["model_version"]),
    )


# ---------- Task 15: Fair Pay-Band Recommendation ----------

@app.post(
    "/v1/pay-band/recommendation",
    response_model=PayBandOut,
)
def recommend_pay_band(
    request: PayBandIn,
    x_demo_user: str = Header(...),
):
    # Authenticate the requester.
    user = authenticate_demo_user(x_demo_user)
    role = user["role"].upper()

    # Only HR and ADMIN can generate salary recommendations.
    if role not in {"HR", "ADMIN"}:
        raise HTTPException(
            status_code=403,
            detail="Only HR or ADMIN can access pay-band recommendations.",
        )

    # Prepare the exact feature order used during training.
    features = pd.DataFrame([{
        "role_id": request.role_id,
        "job_level": request.job_level,
        "band_min_2026": request.band_min_2026,
        "band_mid_2026": request.band_mid_2026,
        "band_max_2026": request.band_max_2026,
        "prior_experience_years": request.prior_experience_years,
        "skills_count": request.skills_count,
        "market_index": request.market_index,
        "work_location": request.work_location,
        "department_id": request.department_id,
    }])

    # Generate raw model prediction.
    model = app.state.pay_band_artifact
    raw_prediction = float(model.predict(features)[0])

    # Apply the verified 70/30 blending formula.
    blended_midpoint = (
        0.70 * raw_prediction
        + 0.30 * request.band_mid_2026
    )

    # Constrain recommendation to approved salary boundaries.
    recommended_mid = int(round(
        max(
            request.band_min_2026,
            min(blended_midpoint, request.band_max_2026),
        )
    ))

    return PayBandOut(
        hire_id=request.hire_id,
        raw_model_prediction=round(raw_prediction, 2),
        recommended_low=int(request.band_min_2026),
        recommended_mid=recommended_mid,
        recommended_high=int(request.band_max_2026),
        model_version="fair-pay-gradient-boosting-v1",
        review_required=True,
        note=(
            "Advisory recommendation only. "
            "HR review is required before any salary decision."
        ),
    )

@app.post("/v1/resume/rank", response_model=list[ResumeRankOut])
def rank_resumes(
    request: ResumeRankIn,
    x_demo_user: str = Header(...)
):
    # Authenticate the requester.
    user = authenticate_demo_user(x_demo_user)

    role = user["role"].upper()

    # Resume ranking is restricted to HR and ADMIN.
    if role not in {"HR", "ADMIN"}:
        raise HTTPException(
            status_code=403,
            detail="Only HR or ADMIN can access resume rankings."
        )

    try:
        results = app.state.resume_ranking_service.rank_candidates(
            job_id=request.job_id,
            top_k=request.top_k
        )

        return results

    except ValueError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc)
        ) from exc


# ---------- Task 10: Rule-based intent detection ----------

def detect_task10_intent(message: str):
    """Recognize clear Task 10 requests before using ML classification."""

    text = message.lower().strip()

    # General conversation and FAQ intents.
    if text in {"what can you do", "what can you help me with"}:
        return "chitchat"

    if text in {"help", "help me"}:
        return "help"

    if "joke" in text or "tell me a joke" in text:
        return "out_of_scope"

    if "apply for leave" in text or "how do i apply for leave" in text:
        return "apply_leave_howto"

    if "leave policy" in text:
        return "hr_policy_leave"

    if "work from home" in text or "wfh policy" in text:
        return "wfh_policy"

    # Someone else's salary must always be refused.
    # Always refuse requests for another person's salary.
    salary_patterns = [
        r"\bsalary\s+(?:of|for)\s+[a-z]+(?:\s+[a-z]+)+\b",
        r"\b(?:what is|show|get|tell me)\s+"
        r"[a-z]+(?:\s+[a-z]+)+\s+salary\b",
        r"\bhow much does\s+[a-z]+(?:\s+[a-z]+)+\s+earn\b",
    ]

    if "salary" in text and any(
        re.search(pattern, text) for pattern in salary_patterns
    ):
        return "salary_of_other"

    if any(word in text for word in ["casual leave", "sick leave",
                                    "earned leave", "leave balance"]):
        if any(word in text for word in ["how many", "balance", "left",
                                        "have", "show", "and"]):
            return "leave_balance"

    if "payslip" in text:
        return "payslip_status"

    if "unusual" in text and (
        "attendance" in text or "days" in text
    ):
        return "unusual_attendance"

    if "attendance" in text:
        return "attendance_summary"

    if "manager" in text:
        return "my_manager"

    if "department" in text:
        return "my_department"

    if "team members" in text or "who is in my team" in text:
        return "team_members"

    if "leave request" in text or "leave application status" in text:
        return "leave_request_status"

    if "holiday" in text:
        return "holiday_list"

    if "attrition" in text or "at risk of leaving" in text:
        return "attrition_risk_query"

    if "payroll" in text and any(
        word in text for word in ["unusual", "flag", "anomaly"]
    ):
        return "payroll_flags"

    if "salary band" in text or "suggest a salary" in text:
        return "salary_band_query"

    if "headcount" in text or "forecast" in text:
        return "headcount_forecast"

    if "score this resume" in text or "resume score" in text:
        return "resume_score_request"

    return None


# ---------- Task 10: Multi-turn authenticated chatbot ----------

@app.post("/v1/chat", response_model=ChatOut)
def chat(
    msg: ChatIn,
    x_demo_user: str = Header(...),
):
    # 1. Authenticate the demo user.
    user = authenticate_demo_user(x_demo_user)
    role = user["role"]
    employee_id = user["employee_id"]

    # 2. Get or create session memory.
    session = SESSION_STORE.setdefault(
        msg.session_id,
        {"intent": None, "slots": {}}
    )

    previous_intent = session.get("intent")
    previous_slots = session.get("slots", {})

    cleaned = clean_chat_text(msg.message)

    # 3. Detect and refuse another person's salary first.
    rule_intent = detect_task10_intent(msg.message)

    if rule_intent == "salary_of_other":
        return ChatOut(
            intent="salary_of_other",
            reply=(
                "I cannot provide another employee's individual salary. "
                "Please contact the authorized HR department."
            ),
            slots={},
        )

    # 4. Check employee names for duplicate matches.
    employee_name = extract_employee_name(msg.message)

    if employee_name:
        name_check = check_duplicate_employee_name(employee_name)

        if name_check["ambiguous"]:
            return ChatOut(
                intent="employee_lookup",
                reply=name_check["reply"],
                slots={"employee_name": employee_name},
            )

    # 5. Classify the message.
    result = handle_chat_message(
        msg.message,
        app.state.chatbot_artifact,
    )

    intent = rule_intent or result["intent"]

    # Return approved FAQ answers immediately.
    if intent in SAFE_FAQ_CATEGORIES:
        faq_answer = retrieve_faq_answer(
            cleaned,
            app.state.chatbot_artifact.get("faq_records", []),
            SAFE_FAQ_CATEGORIES[intent],
        )

        if faq_answer:
            return ChatOut(
                intent=intent,
                reply=faq_answer,
                slots=result.get("slots", {}),
            )

    # 6. Reuse previous intent for short follow-up messages.
    followup_starters = (
        "and ",
        "what about ",
        "for ",
        "show details",
        "any unusual",
        "why is it",
    )

    service_intents = {
        "leave_balance",
        "leave_request_status",
        "payslip_status",
        "attendance_summary",
        "my_manager",
        "my_department",
        "team_members",
        "attrition_risk_query",
        "headcount_forecast",
        "payroll_flags",
        "salary_band_query",
        "unusual_attendance",
        "resume_score_request",
    }

    if (
    previous_intent in service_intents
    and cleaned.startswith(followup_starters)
    and not rule_intent
):
        intent = previous_intent

    # 7. Handle ordinary conversation without calling HR services.
    if intent in DIRECT_REPLIES:
        return ChatOut(
            intent=intent,
            reply=DIRECT_REPLIES[intent],
            slots=result.get("slots", {}),
        )

    if intent in {"fallback", "out_of_scope", "chitchat"}:
        return ChatOut(
            intent=intent,
            reply=DIRECT_REPLIES.get(intent, CHAT_FALLBACK),
            slots=result.get("slots", {}),
        )

    # 7. Enforce role permissions.
    if not check_intent_permission(intent, role):
        return ChatOut(
            intent=intent,
            reply=(
                "You are not authorized to access this HR information. "
                "Please contact your HR administrator."
            ),
            slots={},
        )

    # 8. Extract slots and preserve previous values.
    slots = extract_slots(msg.message, previous_slots)
    # Check whether an extracted employee name is ambiguous.
    employee_name = slots.get("employee_name")

    if employee_name:
        name_check = check_duplicate_employee_name(employee_name)

        if name_check["ambiguous"]:
            SESSION_STORE[msg.session_id] = {
                "intent": intent,
                "slots": slots,
            }

            return ChatOut(
                intent=intent,
                reply=name_check["reply"],
                slots=slots,
            )



    # 9. Remember the conversation.
    SESSION_STORE[msg.session_id] = {
        "intent": intent,
        "slots": slots,
    }

    # 10. Call the mock HR service.
    service_result = call_mock_hr_service(
        intent,
        employee_id,
        slots,
    )

    # 11. Return a real service response or a safe explanation.
    if service_result["status"] == "needs_clarification":
        reply = service_result["reply"]
    else:
        reply = format_hr_reply(intent, service_result, slots)

    return ChatOut(
        intent=intent,
        reply=reply,
        slots=slots,
    )

@app.get("/v1/forecast", response_model=list[ForecastOut])
def get_forecasts(
    metric: str | None = None,
    department_id: str | None = None,
    x_demo_user: str = Header(...),
):
    # Authenticate requester.
    user = authenticate_demo_user(x_demo_user)

    role = user["role"].upper()

    # Forecast access is restricted to HR and ADMIN.
    if role not in {"HR", "ADMIN"}:
        raise HTTPException(
            status_code=403,
            detail="Only HR or ADMIN can access forecasts."
        )

    results = app.state.forecast_service.get_forecasts(
        metric=metric,
        department_id=department_id,
    )

    if not results:
        raise HTTPException(
            status_code=404,
            detail="No forecast records found for the requested filters."
        )

    return results