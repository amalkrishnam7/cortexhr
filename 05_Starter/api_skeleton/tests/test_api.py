import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(
        app,
        headers={"X-Demo-User": "EMP-0188"}
    ) as test_client:
        yield test_client

def attendance_payload():
    return {
        "employee_id": "EMP-0002",
        "scheduled_days": 20,
        "present_days": 20,
        "wfh_days": 18,
        "half_days_unpaid": 0,
        "paid_leave_days": 0,
        "unpaid_absence_days": 0,
        "longest_unpaid_streak_days": 0,
        "late_arrivals": 1,
        "avg_hours_worked": 8.5,
        "overtime_hours": 0.0,
        "attendance_rate": 1.0,
    }


def payroll_payload():
    return {
        "employee_id": "EMP-0002",
        "record_id": "PI-000001",
        "period": "2025-04-01",
        "features": {
            "gross_vs_fixed": 1.1,
            "ded_ratio": 0.2,
            "net_ratio": 0.8,
            "overtime_ratio": 0.1,
            "variable_ratio": 0.05,
            "lop_ratio": 0.0,
            "duplicate_rule": 0,
            "invalid_net_pay_rule": 0,
        },
    }


def test_health_endpoint(client):
    response = client.get("/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_attendance_scoring(client):
    response = client.post(
        "/v1/anomaly/attendance",
        json=attendance_payload(),
    )
    assert response.status_code == 200
    result = response.json()
    assert "anomaly_score" in result
    assert "flagged" in result
    assert "reason_code" in result
    assert "model_version" in result


def test_payroll_scoring(client):
    response = client.post(
        "/v1/anomaly/payroll",
        json=payroll_payload(),
    )
    assert response.status_code == 200
    result = response.json()
    assert "anomaly_score" in result
    assert "flagged" in result
    assert "reason_code" in result
    assert "model_version" in result


def test_missing_attendance_employee_returns_422(client):
    payload = attendance_payload()
    payload.pop("employee_id")

    response = client.post(
        "/v1/anomaly/attendance",
        json=payload,
    )
    assert response.status_code == 422


def test_missing_payroll_feature_returns_422(client):
    payload = payroll_payload()
    payload["features"].pop("gross_vs_fixed")

    response = client.post(
        "/v1/anomaly/payroll",
        json=payload,
    )
    assert response.status_code == 422


def test_batch_limit_returns_422(client):
    payload = {
        "records": [payroll_payload() for _ in range(101)]
    }

    response = client.post(
        "/v1/anomaly/payroll/batch",
        json=payload,
    )
    assert response.status_code == 422

# ---------- Task 9: Chatbot API tests ----------

def test_chat_greeting(client):
    response = client.post(
        "/v1/chat",
        json={
            "message": "Hello",
            "session_id": "test-greeting",
            "user_role": "EMPLOYEE",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["intent"] == "greet"
    assert "Hello!" in result["reply"]


def test_chat_working_hours_faq(client):
    response = client.post(
        "/v1/chat",
        json={
            "message": "What are the office working hours?",
            "session_id": "test-working-hours",
            "user_role": "EMPLOYEE",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["intent"] == "working_hours"
    assert "Monday to Friday" in result["reply"]
    assert "11:00 to 16:00" in result["reply"]


def test_chat_unrelated_question_uses_fallback(client):
    response = client.post(
        "/v1/chat",
        json={
            "message": (
                "Tell me something completely unrelated to HR "
                "about an unknown topic"
            ),
            "session_id": "test-fallback",
            "user_role": "EMPLOYEE",
        },
    )

    assert response.status_code == 200
    result = response.json()
    assert result["intent"] == "fallback"
    assert "contact HR" in result["reply"]


def test_chat_empty_message_uses_fallback(client):
    response = client.post(
        "/v1/chat",
        json={
            "message": "",
            "session_id": "test-empty",
            "user_role": "EMPLOYEE",
        },
    )

    # The endpoint currently handles empty strings in application code,
    # so it may return a fallback rather than HTTP 422.
    assert response.status_code == 200
    assert response.json()["intent"] == "fallback"


# ---------- Task 17: Attrition API tests ----------

def test_employee_can_access_own_attrition_risk(client):
    response = client.get(
        "/v1/attrition/risk/EMP-0002",
        headers={"X-Demo-User": "EMP-0002"},
    )

    assert response.status_code == 200

    result = response.json()
    assert result["employee_id"] == "EMP-0002"
    assert 0 <= result["risk_score_12m"] <= 1
    assert result["risk_band"] in ["Low", "Medium", "High"]
    assert result["model_version"] == "attrition-v2"
    assert result["top_reason_1"]
    assert result["top_reason_2"]
    assert result["top_reason_3"]


def test_employee_cannot_access_another_employee_attrition_risk(client):
    response = client.get(
        "/v1/attrition/risk/EMP-0004",
        headers={"X-Demo-User": "EMP-0002"},
    )

    assert response.status_code == 403


def test_hr_can_access_another_employee_attrition_risk(client):
    response = client.get(
        "/v1/attrition/risk/EMP-0004",
        headers={"X-Demo-User": "EMP-0011"},
    )

    assert response.status_code == 200
    assert response.json()["employee_id"] == "EMP-0004"


def test_unknown_employee_attrition_risk_returns_404(client):
    response = client.get(
        "/v1/attrition/risk/EMP-9999",
        headers={"X-Demo-User": "EMP-0011"},
    )

    assert response.status_code == 404


def test_attrition_endpoint_requires_authentication():
    with TestClient(app) as unauthenticated_client:
        response = unauthenticated_client.get(
            "/v1/attrition/risk/EMP-0002"
        )

    assert response.status_code == 422


# ---------- Task 17: Pay-band API tests ----------

PAY_BAND_TEST_PAYLOAD = {
    "hire_id": "EMP-0001",
    "role_id": "R002",
    "job_level": 1,
    "band_min_2026": 400000,
    "band_mid_2026": 500000,
    "band_max_2026": 650000,
    "prior_experience_years": 0.0,
    "skills_count": 5,
    "market_index": 0.4676,
    "work_location": "Pune",
    "department_id": "D01",
}


def test_hr_can_generate_pay_band_recommendation(client):
    response = client.post(
        "/v1/pay-band/recommendation",
        headers={"X-Demo-User": "EMP-0011"},
        json=PAY_BAND_TEST_PAYLOAD,
    )

    assert response.status_code == 200

    result = response.json()
    assert result["hire_id"] == "EMP-0001"
    assert result["recommended_low"] == 400000
    assert 400000 <= result["recommended_mid"] <= 650000
    assert result["recommended_high"] == 650000
    assert result["review_required"] is True


def test_employee_cannot_generate_pay_band_recommendation(client):
    response = client.post(
        "/v1/pay-band/recommendation",
        headers={"X-Demo-User": "EMP-0188"},
        json=PAY_BAND_TEST_PAYLOAD,
    )

    assert response.status_code == 403


def test_pay_band_endpoint_requires_authentication():
    with TestClient(app) as unauthenticated_client:
        response = unauthenticated_client.post(
            "/v1/pay-band/recommendation",
            json=PAY_BAND_TEST_PAYLOAD,
        )

    assert response.status_code == 422


def test_pay_band_rejects_invalid_salary_boundaries(client):
    payload = PAY_BAND_TEST_PAYLOAD.copy()
    payload["band_mid_2026"] = 350000

    response = client.post(
        "/v1/pay-band/recommendation",
        headers={"X-Demo-User": "EMP-0011"},
        json=payload,
    )

    assert response.status_code == 422


def test_pay_band_rejects_unexpected_fields(client):
    payload = PAY_BAND_TEST_PAYLOAD.copy()
    payload["gender"] = "Female"

    response = client.post(
        "/v1/pay-band/recommendation",
        headers={"X-Demo-User": "EMP-0011"},
        json=payload,
    )

    assert response.status_code == 422
# ---------- Task 17: Resume-ranking API tests ----------

RESUME_TEST_PAYLOAD = {
    "job_id": "J01",
    "top_k": 5,
}


def test_hr_can_rank_candidates(client):
    response = client.post(
        "/v1/resume/rank",
        headers={"X-Demo-User": "EMP-0011"},
        json=RESUME_TEST_PAYLOAD,
    )

    assert response.status_code == 200

    results = response.json()

    assert len(results) == 5
    assert results[0]["resume_id"] == "RES-0138"
    assert results[0]["rank"] == 1
    assert results[0]["job_id"] == "J01"


def test_employee_cannot_access_resume_rankings(client):
    response = client.post(
        "/v1/resume/rank",
        headers={"X-Demo-User": "EMP-0188"},
        json=RESUME_TEST_PAYLOAD,
    )

    assert response.status_code == 403


def test_resume_ranking_unknown_job_returns_404(client):
    payload = {
        "job_id": "J999",
        "top_k": 5,
    }

    response = client.post(
        "/v1/resume/rank",
        headers={"X-Demo-User": "EMP-0011"},
        json=payload,
    )

    assert response.status_code == 404


def test_resume_ranking_requires_authentication():
    with TestClient(app) as unauthenticated_client:
        response = unauthenticated_client.post(
            "/v1/resume/rank",
            json=RESUME_TEST_PAYLOAD,
        )

    assert response.status_code == 422


def test_resume_ranking_rejects_invalid_top_k(client):
    payload = {
        "job_id": "J01",
        "top_k": 100,
    }

    response = client.post(
        "/v1/resume/rank",
        headers={"X-Demo-User": "EMP-0011"},
        json=payload,
    )

    assert response.status_code == 422


# ---------- Task 17: Forecast API tests ----------

def test_hr_can_access_all_forecasts(client):
    response = client.get(
        "/v1/forecast",
        headers={"X-Demo-User": "EMP-0011"},
    )

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 72
    assert results[0]["model_version"] == "seasonal-trend-baseline-0.1"


def test_hr_can_filter_headcount_forecasts(client):
    response = client.get(
        "/v1/forecast?metric=headcount_end&department_id=ALL",
        headers={"X-Demo-User": "EMP-0011"},
    )

    assert response.status_code == 200
    results = response.json()
    assert len(results) == 6
    assert all(item["metric"] == "headcount_end" for item in results)
    assert all(item["department_id"] == "ALL" for item in results)


def test_employee_cannot_access_forecasts(client):
    response = client.get(
        "/v1/forecast",
        headers={"X-Demo-User": "EMP-0188"},
    )

    assert response.status_code == 403


def test_forecast_unknown_metric_returns_404(client):
    response = client.get(
        "/v1/forecast?metric=unknown_metric",
        headers={"X-Demo-User": "EMP-0011"},
    )

    assert response.status_code == 404


def test_forecast_endpoint_requires_authentication():
    with TestClient(app) as unauthenticated_client:
        response = unauthenticated_client.get("/v1/forecast")

    assert response.status_code == 422
