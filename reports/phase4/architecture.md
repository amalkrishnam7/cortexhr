# CortexHR System Architecture

## Overview
CortexHR is an AI-powered HR analytics platform combining a Streamlit frontend, FastAPI backend, machine-learning models, and mock HR services.

## System Components

### 1. Frontend
- Streamlit-based Insights Console
- User-facing dashboards and analytics
- API communication through `api_client.py`
- Displays attendance, payroll, attrition, forecasting, resume screening, fair-pay recommendations, and chatbot results

### 2. Backend API
- FastAPI application
- REST API endpoints
- Model loading and inference
- Input validation and request handling
- Authentication and role-based access controls

### 3. Machine Learning Modules
- Attendance Anomaly Detection
- Payroll Anomaly Detection
- Attrition Prediction
- Chatbot Intent Classification
- Resume Screening
- Fair Pay Recommendation
- Workforce Forecasting

### 4. Mock HR Services
The mock HR service provides demo HR data and service endpoints for:
- Employee information
- Attendance
- Leave
- Payslips
- Team information
- Holidays

### 5. Model Artifacts
Trained model files and supporting artifacts are loaded by the backend for prediction and analysis.

### 6. Monitoring and Evaluation
The monitoring system evaluates:
- Population Stability Index (PSI) data drift
- Resume ranking fairness through twin-resume comparisons
- Pay-gap indicators
- Model monitoring reports and alerts

## Data Flow

1. The user interacts with the Streamlit Insights Console.
2. The frontend sends requests to the FastAPI backend.
3. The backend validates requests and applies access-control rules.
4. The appropriate model or HR service is invoked.
5. The backend processes the result and returns a response.
6. The frontend displays the result to the user.
7. Monitoring processes evaluate data drift and fairness indicators.

## Technology Stack

- Python
- Streamlit
- FastAPI
- Scikit-learn
- XGBoost
- Pandas
- NumPy
- HTTPX
- GitHub Actions

## Limitations

- HR services use mock/demo data.
- Some anomaly-detection models produce false positives and require human review.
- Attrition predictions are affected by detected feature drift.
- Pay recommendations require human review.
- Fairness monitoring results are indicators for investigation, not proof of discrimination.
- In-memory chatbot session storage has limitations in restart and multi-worker environments.

## Deployment

The application components are deployed through Railway:
- CortexHR API
- Mock HR service
- Streamlit Insights Console
