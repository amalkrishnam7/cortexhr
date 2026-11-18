# CortexHR — AI-Powered Workforce Intelligence Platform

CortexHR is an AI-powered HR analytics platform combining attendance and payroll anomaly detection, attrition-risk prediction, fair-pay recommendations, resume ranking, workforce forecasting, an HR chatbot, and model monitoring.

## Live Deployment

**Hosting:** Railway

| Resource | URL |
|---|---|
| Interactive Dashboard | https://cortexhr-production-fe1f8528.up.railway.app/demo |
| API Base URL | https://cortexhr-production-fe1f8528.up.railway.app |
| API Health | https://cortexhr-production-fe1f8528.up.railway.app/v1/health |
| Interactive API Documentation | https://cortexhr-production-fe1f8528.up.railway.app/docs |
| Latest Model Monitoring Report | https://cortexhr-production-fe1f8528.up.railway.app/v1/monitoring |

Open the **Interactive Dashboard** to access the CortexHR modules. Swagger UI is available through the API documentation link.


---

## 1. Overview

CortexHR provides APIs and an interactive dashboard for analyzing workforce information.

- Attendance anomaly detection using a trained Isolation Forest model.
- Payroll anomaly detection for individual records and batches.
- Employee attrition-risk retrieval and explanations.
- Fair pay-band recommendations.
- Resume ranking against job descriptions.
- Six-month workforce forecasting.
- An authenticated HR chatbot.
- Model drift and fairness monitoring.

The APIs use saved model artifacts, service components, validation schemas, and reason-code logic to produce predictions and explanations.

## 2. Project Structure

The following is the main project structure relevant to the API and model artifacts. Additional datasets, reports, notebooks, and supporting files may also be present.

```text
cortexhr/
├── models/
│   ├── __init__.py
│   ├── reason_codes.py
│   ├── attendance_detector.joblib
│   └── payroll_detector.joblib
├── reports/
│   ├── day8/
│   │   └── pytest_results.txt
│   └── day17/
│       └── load_test_results.txt
└── 05_Starter/
    └── api_skeleton/
        ├── app/
        │   ├── __init__.py
        │   ├── main.py
        │   ├── services/
        │   └── templates/
        │       └── index.html
        ├── tests/
        │   └── test_api.py
        ├── requirements.txt
        └── README.md
```

## 3. Prerequisites

- Python installed.
- A project virtual environment.
- Required Python packages installed.
- Required trained model artifacts and supporting datasets/configuration files available in their expected locations.

## 4. Activate the Virtual Environment

From the CortexHR project root:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 5. Install Dependencies

```powershell
python -m pip install -r 05_Starter\api_skeleton\requirements.txt
```

## 6. Start the API Server

From the project root:

```powershell
cd 05_Starter\api_skeleton
python -m uvicorn app.main:app --reload
```

The local API runs at:

- API base: `http://127.0.0.1:8000`
- Interactive API documentation: `http://127.0.0.1:8000/docs`
- Dashboard: `http://127.0.0.1:8000/demo`

Keep the server terminal open while sending requests.

## 7. API Endpoints

All API endpoints use the `/v1` prefix.

| Method | Endpoint | Description | Access |
|---|---|---|---|
| GET | `/v1/health` | Check API health | Public |
| GET | `/v1/monitoring` | Retrieve the latest model monitoring report | API |
| POST | `/v1/anomaly/attendance` | Detect attendance anomalies | API |
| POST | `/v1/anomaly/payroll` | Detect a payroll anomaly | API |
| POST | `/v1/anomaly/payroll/batch` | Detect anomalies in multiple payroll records | API |
| GET | `/v1/attrition/risk/{employee_id}` | Retrieve an employee's 12-month attrition-risk snapshot | Employee own record / HR / ADMIN |
| POST | `/v1/chat` | Submit a message to the HR chatbot | Authenticated demo user |
| POST | `/v1/pay-band/recommendation` | Generate a fair pay-band recommendation | HR / ADMIN |
| POST | `/v1/resume/rank` | Rank resumes against a job description | HR / ADMIN |
| GET | `/v1/forecast` | Retrieve workforce forecasts | HR / ADMIN |

### Authentication

Protected endpoints use the `X-Demo-User` HTTP header with a valid demo employee ID.

```http
X-Demo-User: EMP-0011
```

The backend determines the user's role and permissions. The dashboard does not provide a role selector.

### Common HTTP Status Codes

- `200` — Successful request.
- `403` — Access forbidden.
- `404` — Requested record or forecast not found.
- `422` — Input validation error, missing required fields, or invalid request data.
- `500` / `503` — Server-side or service-availability error, depending on the endpoint.

### Forecast Filters

The forecast endpoint supports optional query parameters:

- `metric`: Forecast metric, such as `headcount_end`.
- `department_id`: Department identifier, such as `ALL` or `D01`.

Example:

```text
GET /v1/forecast?metric=headcount_end&department_id=ALL
```

## 8. Test the Health Endpoint

With the API server running, open a second terminal:

```powershell
curl.exe http://127.0.0.1:8000/v1/health
```

Expected response:

```json
{
  "status": "ok",
  "service": "cortexhr"
}
```

## 9. Test Attendance Anomaly Detection

```powershell
python -c "import requests; p={'employee_id':'EMP-0002','scheduled_days':20,'present_days':20,'wfh_days':18,'half_days_unpaid':0,'paid_leave_days':0,'unpaid_absence_days':0,'longest_unpaid_streak_days':0,'late_arrivals':1,'avg_hours_worked':8.5,'overtime_hours':0,'attendance_rate':1.0}; r=requests.post('http://127.0.0.1:8000/v1/anomaly/attendance',json=p); print('Status:',r.status_code); print(r.text)"
```

Observed response:

```json
{
  "anomaly_score": -0.21561966294721657,
  "flagged": false,
  "reason_code": "NO_ANOMALY",
  "reason_text": "The detector did not flag this record.",
  "money_at_risk": null,
  "model_version": "attendance-v1"
}
```

## 10. Test Payroll Anomaly Detection

```powershell
python -c "import requests; p={'employee_id':'EMP-0002','record_id':'PI-000001','period':'2025-04-01','features':{'gross_vs_fixed':1.1,'ded_ratio':0.2,'net_ratio':0.8,'overtime_ratio':0.1,'variable_ratio':0.05,'lop_ratio':0.0,'duplicate_rule':0,'invalid_net_pay_rule':0}}; r=requests.post('http://127.0.0.1:8000/v1/anomaly/payroll',json=p); print('Status:',r.status_code); print(r.text)"
```

Observed response:

```json
{
  "anomaly_score": -0.05418850516608853,
  "flagged": false,
  "reason_code": "NO_ANOMALY",
  "reason_text": "The detector did not flag this record.",
  "money_at_risk": null,
  "model_version": "payroll-v1"
}
```

The payroll `features` object must contain the numeric features required by the loaded model. The example uses the engineered feature names accepted by the deployed model.

The scores above are from development test records. Results may differ if models or input values change.

## 11. Test Invalid Input

The following request deliberately omits the required `employee_id` field:

```powershell
python -c "import requests; p={'scheduled_days':20,'present_days':19,'avg_hours_worked':8.0,'attendance_rate':0.95}; r=requests.post('http://127.0.0.1:8000/v1/anomaly/attendance',json=p); print('Status:',r.status_code); print(r.text)"
```

Observed result:

- HTTP status: `422`.
- Validation message: `Field required`.
- Missing field: `employee_id`.

This confirms that invalid attendance requests are rejected.

## 12. Batch Payroll Endpoint

Endpoint: `POST /v1/anomaly/payroll/batch`

The batch endpoint accepts between 1 and 100 payroll records per request. Requests containing more than 100 records return HTTP `422`.

The batch endpoint returns the number of records processed and the corresponding result for each record.

## 13. Automated Tests

Run the automated API tests from the `05_Starter/api_skeleton` directory:

```powershell
python -m pytest tests/test_api.py -v
```

## 14. Model and Service Loading

The FastAPI application uses its lifespan startup function to load the required models and services once when the application starts.

Integrated components include:

- Attendance anomaly detection model.
- Payroll anomaly detection model.
- Chatbot intent classification model/service.
- Attrition prediction service.
- Pay-band recommendation model.
- Resume-ranking service.
- Workforce forecasting service.
- Model monitoring report service.

The loaded models and services are reused across API requests instead of being reloaded for every request.

The application also loads the required supporting datasets and configuration files during startup. If a required model or service fails to load, application startup reports an error.

### Smoke Testing

Run the smoke-test script from the directory containing it:

```powershell
python smoke_test.py
```

## 15. Model Monitoring and Fairness Checks

Endpoint: `GET /v1/monitoring`

The endpoint returns the latest monitoring report, including feature Population Stability Index (PSI), twin-resume consistency checks, and pay-gap review metrics.

### Latest monitoring report

The latest report retrieved from the deployed API on **18 November 2026** returned an overall status of **ALERT**.

The report evaluated eight features using 2,389 reference rows and 430 scoring rows.

| Feature | PSI | Report status |
|---|---:|---|
| `months_since_last_raise` | 3.8346 | ALERT |
| `attendance_rate_3m` | 1.4670 | ALERT |
| `tenure_months` | 0.2086 | WATCH |
| `unpaid_leave_days_6m` | 0.1508 | WATCH |
| `comp_ratio` | 0.1038 | WATCH |
| `last_engagement_score` | 0.0569 | OK |
| `total_experience_years` | 0.0510 | OK |
| `last_performance_rating` | 0.0335 | OK |

The two features with ALERT status have substantial distribution shifts and should be investigated before relying on affected model predictions.

### Twin-resume consistency test

| Metric | Result |
|---|---:|
| Resume pairs tested | 25 |
| Jobs compared | 10 |
| Total comparisons | 250 |
| Overall average score gap | 0 |
| Maximum gap | 0 |
| Pairs with nonzero gap | 0 |

The tested equivalent resume pairs had no ranking-score differences in this report.

### Pay-gap review

The latest report included 587 test records.

| Comparison | Actual gap | Predicted gap |
|---|---:|---:|
| Gender | 151,185.37 | 163,423.30 |
| Career gap | 39,208.69 | 70,711.04 |

These group-level gaps are review indicators, not proof of discrimination. The monitoring report explicitly states that no automatic group-based salary adjustments are made.

## 16. HR Assistant

Endpoint: `POST /v1/chat`

The HR Assistant accepts an authenticated demo user's message and a conversation session ID. The response includes an intent classification and a reply from the configured mock HR service.

The deployed dashboard was tested with:

- `Hello` — the chatbot returned a greeting.
- An attrition-risk question — the chatbot classified the intent as `attrition_risk_query`, but the mock HR service returned an unsupported-service message.

Therefore, the chat request/response flow is working, but not every recognized intent is implemented by the current mock HR service.

## 17. Load Testing and Scalability Analysis

### Test Configuration

- Hosting: Railway.
- Endpoint: `/v1/anomaly/attendance`.
- Concurrent requests: 100.
- Workers: 100.
- Test data: Synthetic attendance records.

### Results

| Metric | Result |
|---|---:|
| Total requests | 100 |
| Successful requests | 100 |
| Failed requests | 0 |
| Success rate | 100% |
| Total duration | 5.74 seconds |
| Average response time | 2.735 seconds |
| Median response time | 2.272 seconds |
| 95th percentile | 5.364 seconds |
| Maximum response time | 5.715 seconds |

### Bottleneck Hypothesis

The first likely bottleneck under increased concurrency is CPU contention and increased response latency on the hosted API.

Other potential bottlenecks include:

- Railway CPU and memory limits.
- External Mock HR service latency for endpoints that depend on it.
- Increased memory usage when multiple application workers load separate model instances.

### Observed Outcome

The API handled all 100 simultaneous attendance prediction requests successfully, with zero failures.

The test did not measure CPU or memory consumption and covered only one prediction endpoint. Therefore, sustained capacity and the first actual bottleneck remain unverified.

### Evidence

See `reports/day17/load_test_results.txt`.

## 18. Live Dashboard Usage

Open the deployed dashboard:

https://cortexhr-production-fe1f8528.up.railway.app/demo

The sidebar provides access to these modules:

1. **Overview** — dashboard landing page and API connection status.
2. **Attendance anomalies** — submit an attendance record and inspect its anomaly result.
3. **Payroll anomalies** — analyze a single payroll record or a batch of records.
4. **Attrition risk** — retrieve an employee's 12-month attrition-risk snapshot.
5. **Fair pay recommendation** — generate an advisory salary-band recommendation.
6. **Resume ranking** — rank candidates for a selected job.
7. **Workforce forecast** — retrieve forecast records and filter by metric or department.
8. **HR assistant** — send messages to the authenticated mock HR chatbot.
9. **Model monitoring** — inspect the latest drift and fairness monitoring report.

### Demo usage notes

- Use a valid demo user ID in the dashboard's top-right employee field for protected endpoints.
- The backend determines the user's role and enforces access permissions.
- Use synthetic or approved demo data when testing.
- Fair-pay recommendations are advisory and require HR review before salary decisions.
- Attrition scores are model estimates, not certainty that an employee will leave.
- Monitoring alerts require investigation; they should not be ignored.
- The mock HR chatbot does not currently support every recognized intent.

## 19. Dashboard Validation Summary

The following modules were exercised against the deployed Railway API during dashboard validation:

| Module / test | Observed result |
|---|---|
| Attendance — normal record | Successful response |
| Attendance — suspicious record | Successful response |
| Payroll — normal record | Successful response |
| Payroll — suspicious record | Successful response |
| Payroll — batch records | Two records processed with individual results |
| Attrition risk — employee access | Successful response |
| Attrition risk — HR access | Successful response |
| Fair pay recommendation | Successful response; HR review required |
| Resume ranking | Top-five candidate results returned |
| Workforce forecast | Forecast records returned |
| HR assistant greeting | Successful greeting response |
| HR assistant attrition query | Intent recognized; mock service reports unsupported intent |
| Model monitoring | Report returned with overall status ALERT |

These are observed demo tests, not a claim that every possible input, permission combination, production workload, or model behavior has been exhaustively validated.

## 20. Conclusion

CortexHR integrates attendance and payroll anomaly detection, attrition-risk retrieval, fair-pay recommendations, resume ranking, workforce forecasting, an HR chatbot, and model monitoring.

The application uses Pydantic validation, loads models and services at startup, and includes automated API tests, smoke testing, load testing, and a deployed interactive dashboard.

The deployed dashboard and API are available through Railway. These items should be addressed as part of continued validation and improvement.