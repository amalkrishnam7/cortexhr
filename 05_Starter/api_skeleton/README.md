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

| Method | Endpoint | Description |
|---|---|---|
| GET | `/v1/health` | Check service health |
| POST | `/v1/anomaly/attendance` | Detect attendance anomalies |
| POST | `/v1/anomaly/payroll` | Detect payroll anomalies |
| POST | `/v1/anomaly/payroll/batch` | Score multiple payroll records |
| GET | `/v1/attrition/risk/{employee_id}` | Placeholder for a future task |
| POST | `/v1/chat` | Placeholder for a future task |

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

From the `05_Starter/api_skeleton` directory, run:

```powershell
python -m pytest tests -v
```

Observed result:

```text
6 passed in 6.44s
```

The six tests cover:

1. Health endpoint
2. Attendance scoring
3. Payroll scoring
4. Missing attendance employee ID
5. Missing payroll feature
6. Batch size limit

Test output is saved in:

`reports/day8/pytest_results.txt`

## 14. Model Loading

Both model artifacts are loaded through the FastAPI lifespan startup function:

- `models/attendance_detector.joblib`
- `models/payroll_detector.joblib`

The models and their associated imputers are loaded once when the application starts, rather than being loaded for every request.

## 15. Conclusion

The CortexHR anomaly API has been implemented with attendance and payroll scoring, startup model loading, input validation, automated tests, and a batch payroll endpoint.

The observed tests passed, and the attendance and payroll endpoints returned successful responses during manual testing.
