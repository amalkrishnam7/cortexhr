import pytest
from fastapi.testclient import TestClient
from app.main import app


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as test_client:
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
