
from contextlib import asynccontextmanager
from pathlib import Path
import math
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


# ---------- Existing future-task endpoints ----------

@app.get("/v1/attrition/risk/{employee_id}", response_model=RiskOut)
def attrition(employee_id: str):
    raise HTTPException(
        status_code=501,
        detail="CX-14: load your saved model and explain the score",
    )


@app.post("/v1/chat", response_model=ChatOut)
def chat(msg: ChatIn):
    raise HTTPException(
        status_code=501,
        detail="CX-10: classify intent, fill slots, call the mock services",
    )
