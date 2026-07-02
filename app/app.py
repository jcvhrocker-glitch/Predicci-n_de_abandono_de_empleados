import streamlit as st
import pandas as pd
import joblib
import os

# ==========================
# Configuración de la página
# ==========================

st.set_page_config(
    page_title="Employee Attrition Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================
# Cargar artefactos
# ==========================

BASE_DIR = os.path.dirname(__file__)

model = joblib.load(os.path.join(BASE_DIR, "../models/lightgbm_model.pkl"))
threshold = joblib.load(os.path.join(BASE_DIR, "../models/threshold.pkl"))
feature_columns = joblib.load(os.path.join(BASE_DIR, "../models/features.pkl"))

# ==========================
# Título
# ==========================

st.title("📊 Employee Attrition Prediction")
st.markdown(
    "Predicción del riesgo de abandono de empleados utilizando LightGBM."
)

# ==========================
# Sidebar
# ==========================

with st.sidebar:

    st.header("Información Personal")

    age = st.slider("Age", 18, 60, 35)

    gender = st.selectbox(
        "Gender",
        ["Male", "Female"]
    )

    marital_status = st.selectbox(
        "Marital Status",
        ["Single", "Married", "Divorced"]
    )

    education = st.selectbox(
        "Education",
        [1, 2, 3, 4, 5]
    )

    education_field = st.selectbox(
        "Education Field",
        [
            "Life Sciences",
            "Medical",
            "Marketing",
            "Technical Degree",
            "Human Resources",
            "Other"
        ]
    )

    st.divider()

    st.header("💼 Información Laboral")

    department = st.selectbox(
        "Department",
        [
            "Sales",
            "Research & Development",
            "Human Resources"
        ]
    )

    job_role = st.selectbox(
        "Job Role",
        [
            "Sales Executive",
            "Research Scientist",
            "Laboratory Technician",
            "Manufacturing Director",
            "Healthcare Representative",
            "Manager",
            "Sales Representative",
            "Research Director",
            "Human Resources"
        ]
    )

    business_travel = st.selectbox(
        "Business Travel",
        [
            "Travel_Rarely",
            "Travel_Frequently",
            "Non-Travel"
        ]
    )

    overtime = st.selectbox(
        "OverTime",
        ["No", "Yes"]
    )

    job_level = st.slider("Job Level", 1, 5, 2)
    job_involvement = st.slider("Job Involvement", 1, 4, 3)
    job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
    environment_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
    relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
    work_life_balance = st.slider("Work Life Balance", 1, 4, 3)

    st.divider()

    st.header("💰 Información Salarial")

    monthly_income = st.number_input(
        "Monthly Income",
        min_value=1000,
        max_value=25000,
        value=6000
    )

    monthly_rate = st.number_input(
        "Monthly Rate",
        min_value=1000,
        max_value=30000,
        value=15000
    )

    daily_rate = st.number_input(
        "Daily Rate",
        min_value=100,
        max_value=2000,
        value=800
    )

    hourly_rate = st.number_input(
        "Hourly Rate",
        min_value=30,
        max_value=100,
        value=65
    )

    percent_salary_hike = st.slider(
        "Percent Salary Hike",
        10,
        25,
        15
    )

    stock_option_level = st.slider(
        "Stock Option Level",
        0,
        3,
        1
    )

    st.divider()

    st.header("📈 Experiencia")

    total_working_years = st.slider(
        "Total Working Years",
        0,
        40,
        10
    )

    years_at_company = st.slider(
        "Years At Company",
        0,
        40,
        5
    )

    years_in_current_role = st.slider(
        "Years In Current Role",
        0,
        20,
        3
    )

    years_since_last_promotion = st.slider(
        "Years Since Last Promotion",
        0,
        15,
        1
    )

    years_with_curr_manager = st.slider(
        "Years With Current Manager",
        0,
        20,
        3
    )

    num_companies_worked = st.slider(
        "Number of Companies Worked",
        0,
        10,
        2
    )

    training_times_last_year = st.slider(
        "Training Times Last Year",
        0,
        10,
        3
    )

    distance_from_home = st.slider(
        "Distance From Home",
        1,
        30,
        10
    )

    performance_rating = st.selectbox(
        "Performance Rating",
        [1, 2, 3, 4]
    )

# ==========================
# Predicción
# ==========================

if st.button("Predecir"):

    input_df = pd.DataFrame({
        "Age": [age],
        "BusinessTravel": [business_travel],
        "DailyRate": [daily_rate],
        "Department": [department],
        "DistanceFromHome": [distance_from_home],
        "Education": [education],
        "EducationField": [education_field],
        "EnvironmentSatisfaction": [environment_satisfaction],
        "Gender": [gender],
        "HourlyRate": [hourly_rate],
        "JobInvolvement": [job_involvement],
        "JobLevel": [job_level],
        "JobRole": [job_role],
        "JobSatisfaction": [job_satisfaction],
        "MaritalStatus": [marital_status],
        "MonthlyIncome": [monthly_income],
        "MonthlyRate": [monthly_rate],
        "NumCompaniesWorked": [num_companies_worked],
        "OverTime": [overtime],
        "PercentSalaryHike": [percent_salary_hike],
        "PerformanceRating": [performance_rating],
        "RelationshipSatisfaction": [relationship_satisfaction],
        "StockOptionLevel": [stock_option_level],
        "TotalWorkingYears": [total_working_years],
        "TrainingTimesLastYear": [training_times_last_year],
        "WorkLifeBalance": [work_life_balance],
        "YearsAtCompany": [years_at_company],
        "YearsInCurrentRole": [years_in_current_role],
        "YearsSinceLastPromotion": [years_since_last_promotion],
        "YearsWithCurrManager": [years_with_curr_manager]
    })

    input_encoded = pd.get_dummies(input_df)

    input_encoded = input_encoded.reindex(
        columns=feature_columns,
        fill_value=0
    )

    probability = model.predict_proba(input_encoded)[0][1]

    prediction = int(probability >= threshold)

    prediction_label = (
        "Alto Riesgo"
        if prediction == 1
        else "Bajo Riesgo"
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Probability",
            f"{probability:.2%}"
        )

    with col2:
        st.metric(
            "Threshold",
            f"{threshold:.2f}"
        )

    with col3:
        st.metric(
            "Prediction",
            prediction_label
        )

    st.progress(float(probability))

    if probability < 0.30:
        st.success("🟢 Low Attrition Risk")

    elif probability < 0.60:
        st.warning("🟡 Medium Attrition Risk")

    else:
        st.error("🔴 High Attrition Risk")

    st.subheader("Top Important Features")

    importance = pd.DataFrame({
        "Feature": feature_columns,
        "Importance": model.feature_importances_
    })

    importance = importance.sort_values(
        by="Importance",
        ascending=False
    ).head(10)

    st.bar_chart(
        importance.set_index("Feature")
    )