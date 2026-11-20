# CortexHR v1.0.0 Release Notes

## Release Overview
CortexHR v1.0.0 is a demonstration release of an AI-powered HR analytics platform integrating machine-learning models, HR analytics dashboards, API services, and responsible-AI monitoring.

## Included in This Release
- Streamlit Insights Console
- FastAPI backend
- Attendance anomaly detection
- Payroll anomaly detection
- Attrition prediction
- Chatbot intent classification
- Resume screening
- Fair Pay Recommendation
- Workforce forecasting
- Mock HR service integration
- Model cards for all seven ML models
- Model monitoring and PSI drift detection
- Twin-resume fairness testing
- Pay-gap analysis
- API health and model endpoints
- Architecture documentation and diagram

## Excluded from This Release
- Production integration with real HR systems
- Automated employment decisions
- Automatic salary changes
- Automatic disciplinary actions based on anomaly flags
- Fully production-grade distributed session management
- Guarantees of bias-free or error-free predictions

## Known Limitations
- The platform uses mock/demo HR data and services.
- Attendance and payroll anomaly detection may generate false positives.
- Attrition prediction currently has significant drift alerts for months_since_last_raise and attendance_rate_3m.
- Workforce forecasting backtesting shows mixed performance across forecast targets and methods.
- Fair Pay recommendations require human review.
- Pay-gap differences require further investigation and are not proof of discrimination.
- Resume screening fairness testing covers the tested twin-resume scenarios only.
- Chatbot sessions are stored in memory and may not persist reliably across restarts or multiple workers.
- ML outputs should be treated as decision-support information, not final decisions.

## Release Decision
CortexHR v1.0.0 is suitable for demonstration and controlled evaluation. Models with identified performance or drift limitations must remain subject to human review. The platform should not be treated as a fully validated production HR decision-making system.

## Version
v1.0.0
