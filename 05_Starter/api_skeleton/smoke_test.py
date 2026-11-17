import os
import sys
import httpx

BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
DEMO_USER = os.getenv("DEMO_USER", "EMP-0011")

HEADERS = {"X-Demo-User": DEMO_USER}


def check(name, method, path, **kwargs):
    try:
        response = httpx.request(
            method,
            f"{BASE_URL}{path}",
            headers=HEADERS,
            timeout=30,
            **kwargs,
        )

        if response.status_code == 200:
            print(f"PASS: {name} (HTTP {response.status_code})")
            return True

        print(
            f"FAIL: {name} "
            f"(HTTP {response.status_code}) - {response.text[:300]}"
        )
        return False

    except httpx.RequestError as exc:
        print(f"FAIL: {name} - {exc}")
        return False


def main():
    print(f"Testing CortexHR API: {BASE_URL}")
    print(f"Demo user: {DEMO_USER}")
    print("-" * 55)

    results = []

    # 1. Health check
    results.append(check(
        "Health",
        "GET",
        "/v1/health",
    ))

    # 2. Attendance anomaly detection
    results.append(check(
        "Attendance anomaly",
        "POST",
        "/v1/anomaly/attendance",
        json={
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
        },
    ))

    # 3. Payroll anomaly detection
    results.append(check(
        "Payroll anomaly",
        "POST",
        "/v1/anomaly/payroll",
        json={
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
        },
    ))

    # 4. Chatbot
    results.append(check(
        "HR chatbot",
        "POST",
        "/v1/chat",
        json={
            "message": "Hello",
            "session_id": "smoke-test-session",
            "user_role": "HR",
        },
    ))

    # 5. Attrition risk
    results.append(check(
        "Attrition risk",
        "GET",
        "/v1/attrition/risk/EMP-0004",
    ))

    # 6. Pay-band recommendation
    results.append(check(
        "Pay-band recommendation",
        "POST",
        "/v1/pay-band/recommendation",
        json={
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
        },
    ))

    # 7. Resume ranking
    results.append(check(
        "Resume ranking",
        "POST",
        "/v1/resume/rank",
        json={
            "job_id": "J01",
            "top_k": 5,
        },
    ))

    # 8. Workforce forecasting
    results.append(check(
        "Workforce forecast",
        "GET",
        "/v1/forecast",
    ))

    print("-" * 55)

    passed = sum(results)
    total = len(results)

    print(f"Smoke test result: {passed}/{total} passed")

    if passed != total:
        sys.exit(1)


if __name__ == "__main__":
    main()
