# CortexHR Anomaly Detection API — Task 8

## 1. Overview

CortexHR provides an API for detecting unusual attendance and payroll records using trained Isolation Forest models.

The API uses saved model artifacts and reason-code logic to generate anomaly predictions and explanations.

## 2. Project Structure

```text
cortexhr/
├── models/
│   ├── __init__.py
│   ├── reason_codes.py
│   ├── attendance_detector.joblib
│   └── payroll_detector.joblib
├── reports/
│   └── day8/
│       └── pytest_results.txt
└── 05_Starter/
    └── api_skeleton/
        ├── app/
        │   ├── __init__.py
        │   └── main.py
        ├── tests/
        │   └── test_api.py
        ├── requirements.txt
        └── README.md
```

## 3. Prerequisites

- Python installed
- Project virtual environment created
- Required Python packages installed
- Both trained model artifacts saved in the root `models/` directory

## 4. Activate the Virtual Environment

From the CortexHR project root, run:

```powershell
.\.venv\Scripts\Activate.ps1
```

## 5. Install Dependencies

If dependencies have not been installed:

```powershell
python -m pip install -r 05_Starter\api_skeleton\requirements.txt
```

## 6. Start the API Server

From the project root:

```powershell
cd 05_Starter\api_skeleton
python -m uvicorn app.main:app --reload
```

The API runs at:

`http://127.0.0.1:8000`

Interactive API documentation:

`http://127.0.0.1:8000/docs`

Keep the server terminal open while sending requests.

## 7. API Endpoints

All API endpoints use the `/v1` prefix.

| Method | Endpoint | Description | Access |
|---|---|---|---|
| GET | `/v1/health` | Check API health | Public |
| POST | `/v1/anomaly/attendance` | Detect attendance anomalies | API |
| POST | `/v1/anomaly/payroll` | Detect payroll anomalies | API |
| POST | `/v1/anomaly/payroll/batch` | Detect anomalies in multiple payroll records | API |
| GET | `/v1/attrition/risk/{employee_id}` | Retrieve employee attrition risk and explanations | Employee own record / HR / ADMIN |
| POST | `/v1/chat` | HR chatbot with conversation context | Authenticated demo user |
| POST | `/v1/pay-band/recommendation` | Generate fair pay-band recommendations | HR / ADMIN |
| POST | `/v1/resume/rank` | Rank resumes against a job description | HR / ADMIN |
| GET | `/v1/forecast` | Retrieve workforce forecasts | HR / ADMIN |

### Authentication

Protected endpoints use the `X-Demo-User` HTTP header with a valid demo employee ID.

Example:

```http
X-Demo-User: EMP-0011
```

### Common HTTP Status Codes

- `200` – Successful request
- `403` – Access forbidden
- `404` – Requested record or forecast not found
- `422` – Input validation or missing authentication header error

### Forecast Filters

The forecast endpoint supports optional query parameters:

- `metric`: Forecast metric, such as `headcount_end`
- `department_id`: Department identifier, such as `ALL` or `D01`

Example:

```text
GET /v1/forecast?metric=headcount_end&department_id=ALL
```

## 8. Test the Health Endpoint

Open a second terminal and run:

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

Run this Python command from a second terminal while the server is running:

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

Run:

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

The scores above are from the test records used during development. Results may differ if the models or input values change.

## 11. Test Invalid Input

The following request deliberately omits the required `employee_id` field:

```powershell
python -c "import requests; p={'scheduled_days':20,'present_days':19,'avg_hours_worked':8.0,'attendance_rate':0.95}; r=requests.post('http://127.0.0.1:8000/v1/anomaly/attendance',json=p); print('Status:',r.status_code); print(r.text)"
```

Observed result:

- HTTP status: `422`
- Validation message: `Field required`
- Missing field: `employee_id`

This confirms that invalid attendance requests are rejected.

## 12. Batch Endpoint

Endpoint:

`POST /v1/anomaly/payroll/batch`

The batch endpoint accepts between 1 and 100 payroll records per request. Requests containing more than 100 records return HTTP `422`.

The batch endpoint returns the number of records processed and the corresponding results.

## 13. Automated Tests

Run the automated API tests from the `05_Starter/api_skeleton` directory:

```powershell
python -m pytest tests/test_api.py -v

```


## 14. Model and Service Loading

The FastAPI application uses its lifespan startup function to load the required models and services once when the application starts.

Integrated components include:

- Attendance anomaly detection model
- Payroll anomaly detection model
- Chatbot intent classification model
- Attrition prediction model
- Pay-band recommendation model
- Resume-ranking service
- Workforce forecasting service

The loaded models and services are reused across API requests instead of being reloaded for every request.

The application also loads the required supporting datasets and configuration files during startup.

If a required model or service fails to load, application startup reports an error.

### Smoke Testing

Run the smoke-test script:

```powershell
python smoke_test.py
```
## 15. Conclusion

The CortexHR API integrates attendance and payroll anomaly detection, attrition risk prediction, HR chatbot functionality, pay-band recommendations, resume ranking, and workforce forecasting.

The application uses Pydantic validation, loads models and services at startup, and includes automated API tests and a smoke-test script.

## 16. Load Testing and Scalability Analysis

### Test Configuration
- Hosting: Railway
- Endpoint: `/v1/anomaly/attendance`
- Concurrent requests: 100
- Workers: 100
- Test data: Synthetic attendance records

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


## Live Deployment

**Hosting:** Railway

### Application URLs

| Resource | URL |
|---|---|
| API Base URL | https://cortexhr-production-fe1f8528.up.railway.app |
| Attendance Demo | https://cortexhr-production-fe1f8528.up.railway.app/demo |
| API Health | https://cortexhr-production-fe1f8528.up.railway.app/v1/health |
| API Documentation | https://cortexhr-production-fe1f8528.up.railway.app/docs |

### How to use

1. Open the Attendance Demo URL.
2. Enter employee attendance details.
3. Click Analyze Attendance.
4. View the anomaly prediction and explanation.
