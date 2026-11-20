
import json
import uuid

import pandas as pd
import plotly.express as px
import streamlit as st

from api_client import (
    APIError,
    health_check,
    get_attrition_risk,
    detect_attendance_anomaly,
    detect_payroll_anomaly,
    chat_with_assistant,
    rank_resumes,
    get_forecasts,
    recommend_pay_band,
)

# ---------------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------------
st.set_page_config(
    page_title="CortexHR Insights",
    page_icon="🧠",
    layout="wide",
)

# ---------------------------------------------------------
# STYLING
# ---------------------------------------------------------
st.markdown("""
<style>
.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}
.ai-label {
    padding: 0.6rem 0.8rem;
    border-radius: 8px;
    background-color: #fff3cd;
    color: #856404;
    font-size: 0.85rem;
    margin-bottom: 1rem;
}
</style>
""", unsafe_allow_html=True)


# ---------------------------------------------------------
# HELPERS
# ---------------------------------------------------------
AI_WARNING = "AI-generated, for human review"


def show_ai_warning():
    st.markdown(
        f'<div class="ai-label">⚠️ {AI_WARNING}</div>',
        unsafe_allow_html=True,
    )


def show_result(data):
    show_ai_warning()
    st.json(data)


def show_api_error(error):
    st.error(f"Unable to complete the request: {error}")


def initialize_session():
    if "chat_session_id" not in st.session_state:
        st.session_state.chat_session_id = str(uuid.uuid4())

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


initialize_session()


# ---------------------------------------------------------
# HEADER
# ---------------------------------------------------------
st.title("🧠 CortexHR Insights Console")
st.caption("AI-powered HR insights and decision-support tools")

st.markdown("""
Explore workforce insights, identify unusual records, interact with the HR
assistant, evaluate job-related resume matches, and review forecasts.
""")

# ---------------------------------------------------------
# SIDEBAR
# ---------------------------------------------------------
with st.sidebar:
    st.header("Settings")

    demo_user = st.text_input(
        "Demo user",
        value="EMP-0011",
        help="Enter a valid demo employee ID.",
    )

    st.divider()

    st.subheader("API Status")

    try:
        health = health_check()

        if health.get("status") == "ok":
            st.success("API Connected")
        else:
            st.warning("API responded, but status is unexpected.")

        st.caption(f"Service: {health.get('service', 'Unknown')}")

    except APIError as e:
        st.error("API unavailable")
        st.caption(str(e))

    st.divider()

    st.caption(
        "AI outputs are decision-support information. "
        "Always review results and use appropriate human judgment."
    )


# ---------------------------------------------------------
# TABS
# ---------------------------------------------------------
tab_risks, tab_anomalies, tab_assistant, tab_resume, tab_forecast, tab_fair_pay, tab_monitoring = st.tabs(
    [
        "🛡️ Risks",
        "🔎 Anomalies",
        "💬 Assistant",
        "📄 Resume Screener",
        "📈 Forecast",
        "💰 Fair Pay Recommendations",
        "📊 Monitoring",
    ]
)

# =========================================================
# TAB 1 - RISKS
# =========================================================
with tab_risks:
    st.header("Employee Attrition Risk")
    st.write("Retrieve the model's attrition-risk assessment for an employee.")

    with st.form("risk_form"):
        employee_id = st.text_input("Employee ID")
        risk_submit = st.form_submit_button("Analyze Risk")

    if risk_submit:
        if not employee_id.strip():
            st.warning("Please enter an employee ID.")
        else:
            try:
                with st.spinner("Retrieving risk assessment..."):
                    result = get_attrition_risk(
                        employee_id.strip(),
                        demo_user=demo_user,
                    )

                show_ai_warning()

                if isinstance(result, dict):
                    score = result.get("risk_score_12m")

                    if score is not None:
                        st.metric(
                            "12-Month Risk Score",
                            f"{score:.1%}"
                        )

                    st.subheader("Risk Assessment")
                    st.write("**Risk Band:**", result.get("risk_band", "N/A"))
                    st.write("**Employee ID:**", result.get("employee_id", "N/A"))

                    st.subheader("Model Explanations")

                    reasons = [
                        result.get("top_reason_1"),
                        result.get("top_reason_2"),
                        result.get("top_reason_3"),
                    ]

                    for i, reason in enumerate(reasons, start=1):
                        if reason:
                            st.write(f"{i}. {reason}")

                    st.caption(
                        f"Model version: {result.get('model_version', 'N/A')}"
                    )

                    with st.expander("View full API response"):
                        st.json(result)

                else:
                    st.json(result)

            except APIError as e:
                show_api_error(e)


# =========================================================
# TAB 2 - ANOMALIES
# =========================================================
with tab_anomalies:
    st.header("Anomaly Detection")
    st.write("Check attendance or payroll records for unusual patterns.")

    anomaly_type = st.radio(
        "Choose anomaly type",
        ["Attendance", "Payroll"],
        horizontal=True,
    )

    # -----------------------------------------------------
    # ATTENDANCE
    # -----------------------------------------------------
    if anomaly_type == "Attendance":
        st.subheader("Attendance Anomaly Analysis")

        with st.form("attendance_form"):
            emp_id = st.text_input("Employee ID")

            col1, col2 = st.columns(2)

            with col1:
                scheduled_days = st.number_input(
                    "Scheduled Days",
                    min_value=0,
                    max_value=366,
                    value=22,
                )

                present_days = st.number_input(
                    "Present Days",
                    min_value=0,
                    max_value=366,
                    value=22,
                )

                wfh_days = st.number_input(
                    "Work From Home Days",
                    min_value=0,
                    value=0,
                )

                paid_leave = st.number_input(
                    "Paid Leave Days",
                    min_value=0,
                    value=0,
                )

                unpaid_absence = st.number_input(
                    "Unpaid Absence Days",
                    min_value=0,
                    value=0,
                )

            with col2:
                half_days = st.number_input(
                    "Half Days Unpaid",
                    min_value=0,
                    value=0,
                )

                longest_streak = st.number_input(
                    "Longest Unpaid Streak (Days)",
                    min_value=0,
                    value=0,
                )

                late_arrivals = st.number_input(
                    "Late Arrivals",
                    min_value=0,
                    value=0,
                )

                avg_hours = st.number_input(
                    "Average Hours Worked",
                    min_value=0.0,
                )

                overtime = st.number_input(
                    "Overtime Hours",
                    min_value=0.0,
                )

            attendance_rate = st.number_input(
                "Attendance Rate",
                min_value=0.0,
                max_value=1.0,
                value=1.0,
                step=0.05,
                help="Enter as decimal. For example, 95% = 0.95",
            )

            attendance_submit = st.form_submit_button(
                "Analyze Attendance"
            )

        if attendance_submit:
            if not emp_id.strip():
                st.warning("Please enter an employee ID.")
            elif present_days > scheduled_days:
                st.warning("Present days cannot exceed scheduled days.")
            else:
                payload = {
                    "employee_id": emp_id.strip(),
                    "scheduled_days": int(scheduled_days),
                    "present_days": int(present_days),
                    "wfh_days": int(wfh_days),
                    "half_days_unpaid": int(half_days),
                    "paid_leave_days": int(paid_leave),
                    "unpaid_absence_days": int(unpaid_absence),
                    "longest_unpaid_streak_days": int(longest_streak),
                    "late_arrivals": int(late_arrivals),
                    "avg_hours_worked": float(avg_hours),
                    "overtime_hours": float(overtime),
                    "attendance_rate": float(attendance_rate),
                }

                try:
                    with st.spinner("Analyzing attendance..."):
                        result = detect_attendance_anomaly(payload)

                    st.subheader("Analysis Result")
                    show_result(result)

                except APIError as e:
                    show_api_error(e)

    # -----------------------------------------------------
    # PAYROLL
    # -----------------------------------------------------
    elif anomaly_type == "Payroll":
        st.subheader("Payroll Anomaly Analysis")

        st.info(
            "Provide the payroll record details and numerical features "
            "used by the anomaly model."
        )

        with st.form("payroll_form"):
            payroll_employee = st.text_input("Employee ID")
            record_id = st.text_input("Record ID")
            period = st.text_input(
                "Payroll Period",
                placeholder="2026-01",
            )

            features_text = st.text_area(
                "Payroll Features (JSON)",
                 value='''{
                "gross_vs_fixed": 1.05,
                 "ded_ratio": 0.08,
                 "net_ratio": 0.92,
                 "overtime_ratio": 0.05,
                 "variable_ratio": 0.10,
                 "lop_ratio": 0.00
            }''',
                height=250,
                help="Enter the numerical features required by the payroll anomaly model.",
        )
    

            payroll_submit = st.form_submit_button(
                "Analyze Payroll"
            )

        if payroll_submit:
            try:
                features = json.loads(features_text)

                if not isinstance(features, dict) or not features:
                    raise ValueError(
                        "Features must be a non-empty JSON object."
                    )

                if not all(
                    isinstance(value, (int, float))
                    and not isinstance(value, bool)
                    for value in features.values()
                ):
                    raise ValueError(
                        "All payroll feature values must be numeric."
                    )

                payload = {
                    "employee_id": payroll_employee.strip(),
                    "record_id": record_id.strip(),
                    "period": period.strip(),
                    "features": features,
                }

                if not all(
                    [payroll_employee.strip(), record_id.strip(), period.strip()]
                ):
                    st.warning(
                        "Please fill in Employee ID, Record ID, and Period."
                    )
                else:
                    with st.spinner("Analyzing payroll..."):
                        result = detect_payroll_anomaly(payload)

                    st.subheader("Analysis Result")
                    show_result(result)

            except json.JSONDecodeError:
                st.error("Invalid JSON. Please correct the payroll features.")
            except ValueError as e:
                st.error(str(e))
            except APIError as e:
                show_api_error(e)


# =========================================================
# TAB 3 - ASSISTANT
# =========================================================
with tab_assistant:
    st.header("CortexHR AI Assistant")
    st.write("Ask questions about HR policies, processes, and workforce topics.")

    user_role = st.selectbox(
        "User role",
        ["EMPLOYEE", "HR", "MANAGER"],
    )

    # Display previous chat messages
    for item in st.session_state.chat_history:
        with st.chat_message(item["role"]):
            st.markdown(item["content"])

    message = st.chat_input("Ask CortexHR Assistant...")

    if message:
        st.session_state.chat_history.append(
            {"role": "user", "content": message}
        )

        with st.chat_message("user"):
            st.markdown(message)

        try:
            with st.spinner("Assistant is thinking..."):
                result = chat_with_assistant(
                    message=message,
                    session_id=st.session_state.chat_session_id,
                    user_role=user_role,
                    demo_user=demo_user,
                )

            reply = result.get(
                "reply",
                "The assistant returned no reply.",
            )

            with st.chat_message("assistant"):
                show_ai_warning()
                st.markdown(reply)

            st.session_state.chat_history.append(
                {"role": "assistant", "content": reply}
            )

        except APIError as e:
            show_api_error(e)


# =========================================================
# TAB 4 - RESUME SCREENER
# =========================================================
with tab_resume:
    st.header("Resume Screener")
    st.write(
        "Compare resumes against a job using job-related skill "
        "and experience information."
    )

    st.warning(
        "Resume ranking is assistive only. Do not use AI ranking "
        "as the sole basis for hiring or rejection."
    )

    with st.form("resume_form"):
        job_id = st.text_input(
            "Job ID",
            placeholder="Enter an existing job ID",
        )

        top_k = st.slider(
            "Number of resumes to return",
            min_value=1,
            max_value=50,
            value=10,
        )

        resume_submit = st.form_submit_button("Rank Resumes")

    if resume_submit:
        if not job_id.strip():
            st.warning("Please enter a Job ID.")
        else:
            try:
                with st.spinner("Evaluating job-related matches..."):
                    result = rank_resumes(
                        job_id=job_id.strip(),
                        top_k=top_k,
                        demo_user=demo_user,
                    )

                show_ai_warning()

                if isinstance(result, list) and result:
                    df = pd.DataFrame(result)

                    preferred_columns = [
                        "rank",
                        "resume_id",
                        "job_title",
                        "final_score",
                        "required_skill_coverage",
                        "nice_skill_coverage",
                        "experience_years",
                        "matched_required_skills",
                        "missing_required_skills",
                        "matched_nice_skills",
                    ]

                    available_columns = [
                        col for col in preferred_columns
                        if col in df.columns
                    ]

                    if available_columns:
                        st.dataframe(
                            df[available_columns],
                            use_container_width=True,
                        )
                    else:
                        st.dataframe(df, use_container_width=True)

                    with st.expander("View complete ranking response"):
                        st.json(result)

                elif result:
                    st.json(result)
                else:
                    st.info("No resume results were returned.")

            except APIError as e:
                show_api_error(e)


# =========================================================
# TAB 5 - FORECAST
# =========================================================
with tab_forecast:
    st.header("Workforce Forecast")
    st.write("Explore forecast values returned by the CortexHR API.")

    with st.form("forecast_form"):
        metric = st.text_input(
            "Metric",
            placeholder="Leave empty to retrieve all available metrics",
        )

        department_id = st.text_input(
            "Department ID",
            placeholder="Optional",
        )

        forecast_submit = st.form_submit_button(
            "Load Forecast"
        )

    if forecast_submit:
        try:
            with st.spinner("Loading forecast data..."):
                result = get_forecasts(
                    metric=metric.strip() or None,
                    department_id=department_id.strip() or None,
                    demo_user=demo_user,
                )

            show_ai_warning()

            if isinstance(result, list) and result:
                df = pd.DataFrame(result)

                if "forecast_month" in df.columns:
                    try:
                        df["forecast_month"] = pd.to_datetime(
                            df["forecast_month"]
                        )
                    except Exception:
                        pass

                st.subheader("Forecast Data")
                st.dataframe(
                    df,
                    use_container_width=True,
                )

                if (
                    "forecast_month" in df.columns
                    and "forecast_value" in df.columns
                ):
                    chart_df = df.copy()

                    if "metric" in chart_df.columns:
                        chart_df["metric"] = chart_df["metric"].astype(str)

                    if "department_id" in chart_df.columns:
                        chart_df["department_id"] = (
                            chart_df["department_id"].astype(str)
                        )

                    chart_df = chart_df.sort_values("forecast_month")

                    st.subheader("Forecast Visualization")

                    if "metric" in chart_df.columns:
                        fig = px.line(
                            chart_df,
                            x="forecast_month",
                            y="forecast_value",
                            color="metric",
                            markers=True,
                            title="Workforce Forecast",
                        )
                    else:
                        fig = px.line(
                            chart_df,
                            x="forecast_month",
                            y="forecast_value",
                            markers=True,
                            title="Workforce Forecast",
                        )

                    st.plotly_chart(
                        fig,
                        use_container_width=True,
                    )

                with st.expander("Forecast Metadata"):
                    metadata_columns = [
                        "method",
                        "trained_through",
                        "model_version",
                        "forecast_id",
                    ]

                    for col in metadata_columns:
                        if col in df.columns:
                            st.write(
                                f"**{col.replace('_', ' ').title()}:**"
                            )
                            st.write(df[col].dropna().unique().tolist())

            elif result:
                st.json(result)
            else:
                st.info("No forecast data was returned.")

        except APIError as e:
            show_api_error(e)

# =========================================================
# TAB 6 - FAIR PAY RECOMMENDATIONS
# =========================================================
with tab_fair_pay:
    st.header("Fair Pay Recommender")
    st.write(
        "Generate a salary recommendation based on role, experience, "
        "skills, market information, and salary band."
    )

    show_ai_warning()

    st.info(
        "This recommendation is advisory only. HR must review the "
        "recommendation before making any compensation decision."
    )

    with st.form("fair_pay_form"):
        st.subheader("Employee & Role Information")

        col1, col2 = st.columns(2)

        with col1:
            hire_id = st.text_input("Employee / Hire ID")
            role_id = st.text_input("Role ID")
            job_level = st.number_input(
                "Job Level",
                min_value=1,
                max_value=20,
                value=1,
                step=1,
            )
            department_id = st.text_input("Department ID")

        with col2:
            work_location = st.text_input("Work Location")
            prior_experience_years = st.number_input(
                "Prior Experience (Years)",
                min_value=0.0,
                value=1.0,
                step=0.5,
            )
            skills_count = st.number_input(
                "Skills Count",
                min_value=0,
                value=5,
                step=1,
            )
            market_index = st.number_input(
                "Market Index",
                min_value=0.0,
                value=1.0,
                step=0.1,
            )

        st.subheader("2026 Salary Band (₹ per year)")

        col3, col4, col5 = st.columns(3)

        with col3:
            band_min_2026 = st.number_input(
                "Band Minimum (₹)",
                min_value=1.0,
                value=300000.0,
                step=10000.0,
            )

        with col4:
            band_mid_2026 = st.number_input(
                "Band Midpoint (₹)",
                min_value=1.0,
                value=500000.0,
                step=10000.0,
            )

        with col5:
            band_max_2026 = st.number_input(
                "Band Maximum (₹)",
                min_value=1.0,
                value=700000.0,
                step=10000.0,
            )

        pay_submit = st.form_submit_button(
            "Generate Fair Pay Recommendation",
            use_container_width=True,
        )

    if pay_submit:
        if not hire_id.strip() or not role_id.strip() or not department_id.strip() or not work_location.strip():
            st.error(
                "Please fill in Employee/Hire ID, Role ID, "
                "Department ID, and Work Location."
            )

        elif not (
            band_min_2026 <= band_mid_2026 <= band_max_2026
        ):
            st.error(
                "Salary bands must satisfy: Minimum ≤ Midpoint ≤ Maximum."
            )

        else:
            payload = {
                "hire_id": hire_id.strip(),
                "role_id": role_id.strip(),
                "job_level": int(job_level),
                "band_min_2026": float(band_min_2026),
                "band_mid_2026": float(band_mid_2026),
                "band_max_2026": float(band_max_2026),
                "prior_experience_years": float(
                    prior_experience_years
                ),
                "skills_count": int(skills_count),
                "market_index": float(market_index),
                "work_location": work_location.strip(),
                "department_id": department_id.strip(),
            }

            try:
                with st.spinner("Generating salary recommendation..."):
                    result = recommend_pay_band(
                        payload,
                        demo_user=demo_user,
                    )

                st.success("Fair Pay Recommendation Generated")

                st.subheader("Recommendation Results")

                col1, col2, col3 = st.columns(3)

                with col1:
                    st.metric(
                        "Recommended Minimum",
                        f"₹{result['recommended_low']:,.0f}",
                    )

                with col2:
                    st.metric(
                        "Recommended Salary",
                        f"₹{result['recommended_mid']:,.0f}",
                    )

                with col3:
                    st.metric(
                        "Recommended Maximum",
                        f"₹{result['recommended_high']:,.0f}",
                    )

                st.write(
                    "**Raw Model Prediction:** "
                    f"₹{result['raw_model_prediction']:,.2f}"
                )

                st.write(
                    "**Model Version:** "
                    f"{result['model_version']}"
                )

                if result.get("review_required"):
                    st.warning(
                        "Human review is required before any salary decision."
                    )

                st.info(result.get("note", ""))

                with st.expander("View submitted employee information"):
                    st.json(payload)

            except APIError as e:
                show_api_error(e)



# =========================================================
# TAB 7 - MODEL DRIFT MONITORING
# =========================================================
with tab_monitoring:
    st.header("Model Drift Monitoring")

    st.write(
        "Monitor changes in employee data distributions and identify "
        "features that may require investigation."
    )

    from pathlib import Path
    import json

    monitoring_file = (
        Path(__file__).resolve().parents[1]
        / "reports"
        / "day18"
        / "monitoring_status.json"
    )

    if not monitoring_file.exists():
        st.error(
            "Monitoring data file not found. "
            "Expected reports/day18/monitoring_status.json"
        )
    else:
        with open(monitoring_file, "r", encoding="utf-8") as file:
            monitoring_data = json.load(file)

        features = monitoring_data.get("psi_features", [])

        alert_count = sum(
            1 for f in features if f.get("status") == "ALERT"
        )
        watch_count = sum(
            1 for f in features if f.get("status") == "WATCH"
        )
        ok_count = sum(
            1 for f in features if f.get("status") == "OK"
        )

        overall_status = monitoring_data.get("status", "UNKNOWN")

        # Overall monitoring status
        if overall_status == "ALERT":
            st.error(f"Overall Monitoring Status: {overall_status}")
        elif overall_status == "WATCH":
            st.warning(f"Overall Monitoring Status: {overall_status}")
        else:
            st.success(f"Overall Monitoring Status: {overall_status}")

        # Status summary
        col1, col2, col3, col4 = st.columns(4)

        col1.metric("Features Monitored", len(features))
        col2.metric("Alerts", alert_count)
        col3.metric("Watch", watch_count)
        col4.metric("Healthy", ok_count)

        st.divider()

        # Drift explanation
        st.subheader("What is Data Drift?")
        st.info(
            "Data drift occurs when the distribution of incoming employee "
            "data changes compared with the reference data used previously. "
            "Significant drift may affect model reliability and should be "
            "investigated before relying on predictions."
        )

        # PSI results
        st.subheader("Feature Drift Analysis")

        if features:
            drift_df = pd.DataFrame(features)

            drift_df = drift_df.sort_values(
                by="psi",
                ascending=False
            )

            display_df = drift_df[
                [
                    "feature",
                    "psi",
                    "status",
                    "reference_missing_pct",
                    "scoring_missing_pct",
                ]
            ].copy()

            display_df.columns = [
                "Feature",
                "PSI Score",
                "Status",
                "Reference Missing %",
                "Scoring Missing %",
            ]

            display_df["PSI Score"] = display_df["PSI Score"].round(4)

            st.dataframe(
                display_df,
                use_container_width=True,
                hide_index=True,
            )

            # Highest drift features
            st.subheader("Highest Drift Features")

            alert_features = drift_df[
                drift_df["status"] == "ALERT"
            ]

            if not alert_features.empty:
                for _, feature in alert_features.iterrows():
                    st.warning(
                        f"**{feature['feature']}** — "
                        f"PSI: {feature['psi']:.4f}"
                    )

            # Action recommendations
            st.subheader("Recommended Actions")

            for action in monitoring_data.get(
                "recommended_action_plan", []
            ):
                st.markdown(f"- {action}")

        # Last monitoring check
        checked_at = monitoring_data.get("checked_at_utc")

        if checked_at:
            st.caption(
                f"Last monitoring check (UTC): {checked_at}"
            )

        st.caption(
            "Drift alerts are investigation signals, not proof of model failure. "
            "Review data quality, population changes, and model performance "
            "before taking HR-related action."
        )

# ---------------------------------------------------------
# FOOTER
# ---------------------------------------------------------
st.divider()

st.caption(
    "CortexHR Insights Console | AI-generated insights are for human review. "
    "Use responsible judgment and applicable HR policies."
)
