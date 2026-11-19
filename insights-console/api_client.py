
import os
import requests
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "").rstrip("/")
TIMEOUT = 30


class APIError(Exception):
    """Friendly API error for the frontend."""
    pass


def _headers(demo_user=None):
    headers = {}

    if demo_user:
        headers["x-demo-user"] = demo_user

    return headers


def _request(method, endpoint, params=None, payload=None, demo_user=None):
    """Centralized API request handler."""

    if not API_BASE_URL:
        raise APIError("API URL is not configured.")

    url = f"{API_BASE_URL}/{endpoint.lstrip('/')}"

    try:
        response = requests.request(
            method=method,
            url=url,
            params=params,
            json=payload,
            headers=_headers(demo_user),
            timeout=TIMEOUT
        )

        response.raise_for_status()

        if not response.content:
            return {}

        return response.json()

    except requests.exceptions.Timeout:
        raise APIError("The server took too long to respond. Please try again.")

    except requests.exceptions.ConnectionError:
        raise APIError("Unable to connect to CortexHR. Please check the API.")

    except requests.exceptions.HTTPError:
        try:
            detail = response.json().get("detail", response.text)
        except Exception:
            detail = response.text

        raise APIError(f"API returned an error: {detail}")

    except requests.exceptions.RequestException:
        raise APIError("Something went wrong while communicating with the API.")


# --------------------------------------------------
# HEALTH / MONITORING
# --------------------------------------------------

def health_check():
    return _request("GET", "/v1/health")


def get_monitoring():
    return _request("GET", "/v1/monitoring")


# --------------------------------------------------
# ATTRITION RISK
# --------------------------------------------------

def get_attrition_risk(employee_id, demo_user):
    return _request(
        "GET",
        f"/v1/attrition/risk/{employee_id}",
        demo_user=demo_user
    )


# --------------------------------------------------
# ATTENDANCE ANOMALY
# --------------------------------------------------

def detect_attendance_anomaly(data):
    return _request(
        "POST",
        "/v1/anomaly/attendance",
        payload=data
    )


# --------------------------------------------------
# PAYROLL ANOMALY
# --------------------------------------------------

def detect_payroll_anomaly(data):
    return _request(
        "POST",
        "/v1/anomaly/payroll",
        payload=data
    )


def detect_payroll_batch(data):
    return _request(
        "POST",
        "/v1/anomaly/payroll/batch",
        payload=data
    )


# --------------------------------------------------
# AI ASSISTANT
# --------------------------------------------------

def chat_with_assistant(message, session_id, user_role="EMPLOYEE", demo_user=None):
    payload = {
        "message": message,
        "session_id": session_id,
        "user_role": user_role
    }

    return _request(
        "POST",
        "/v1/chat",
        payload=payload,
        demo_user=demo_user
    )


# --------------------------------------------------
# RESUME SCREENER
# --------------------------------------------------

def rank_resumes(job_id, top_k=10, demo_user=None):
    payload = {
        "job_id": job_id,
        "top_k": top_k
    }

    return _request(
        "POST",
        "/v1/resume/rank",
        payload=payload,
        demo_user=demo_user
    )


# --------------------------------------------------
# FORECAST
# --------------------------------------------------

def get_forecasts(metric=None, department_id=None, demo_user=None):
    params = {}

    if metric:
        params["metric"] = metric

    if department_id:
        params["department_id"] = department_id

    return _request(
        "GET",
        "/v1/forecast",
        params=params,
        demo_user=demo_user
    )


# --------------------------------------------------
# PAY BAND RECOMMENDATION
# --------------------------------------------------

def recommend_pay_band(data, demo_user=None):
    return _request(
        "POST",
        "/v1/pay-band/recommendation",
        payload=data,
        demo_user=demo_user
    )
