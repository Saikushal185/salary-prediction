"""Streamlit app: enter employee details, get a predicted monthly salary.

Run from the project root:
    streamlit run streamlit_app/app.py
(Train first with `python src/train.py` to create models/salary_model.joblib.)
"""

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data_prep import CATEGORICAL_FEATURES, engineer_features, load_data
from intervals import predict_interval

MODEL_PATH = ROOT / "models" / "salary_model.joblib"

st.set_page_config(page_title="Salary Predictor", page_icon="💰")
st.title("💰 Employee Salary Predictor")


@st.cache_resource
def get_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def get_choices():
    """Valid category values pulled from the training data."""
    df = load_data()
    return {col: sorted(df[col].unique()) for col in CATEGORICAL_FEATURES}


if not MODEL_PATH.exists():
    st.error("Model not found. Run `python src/train.py` first.")
    st.stop()

bundle = get_model()
choices = get_choices()

st.caption(f"Model: {bundle['name']} (trained on the IBM HR dataset)")

with st.form("employee"):
    c1, c2 = st.columns(2)
    age = c1.number_input("Age", 18, 65, 32)
    total_years = c1.number_input("Total working years", 0, 45, 8)
    years_at_company = c1.number_input("Years at company", 0, 45, 4)
    job_level = c1.selectbox("Job level (1=entry, 5=executive)", [1, 2, 3, 4, 5])
    education = c2.selectbox("Education (1=Below College … 5=Doctor)", [1, 2, 3, 4, 5], index=2)
    department = c2.selectbox("Department", choices["Department"])
    job_role = c2.selectbox("Job role", choices["JobRole"])
    gender = c2.selectbox("Gender", choices["Gender"])
    overtime = c1.selectbox("Works overtime?", choices["OverTime"])
    travel = c2.selectbox("Business travel", choices["BusinessTravel"])
    submitted = st.form_submit_button("Predict salary", use_container_width=True)

if submitted:
    if years_at_company > total_years:
        st.warning("Years at company cannot exceed total working years.")
        st.stop()

    row = pd.DataFrame([{
        "Age": age, "TotalWorkingYears": total_years, "YearsAtCompany": years_at_company,
        "JobLevel": job_level, "Education": education, "Department": department,
        "JobRole": job_role, "Gender": gender, "OverTime": overtime,
        "BusinessTravel": travel,
    }])
    row = engineer_features(row)
    # One-hot encode and align to the exact training column order.
    row = pd.get_dummies(row, columns=CATEGORICAL_FEATURES)
    row = row.reindex(columns=bundle["columns"], fill_value=0)

    monthly = float(bundle["model"].predict(row)[0])
    st.success(f"Predicted monthly income: **${monthly:,.0f}**  (≈ ${monthly * 12:,.0f}/year)")

    # 80% prediction interval from the quantile models (if present in the bundle).
    if bundle.get("quantile_models"):
        pi = predict_interval(bundle["quantile_models"], row).iloc[0]
        lo, hi = float(pi["lower"]), float(pi["upper"])
        st.info(
            f"**80% prediction interval:** ${lo:,.0f} – ${hi:,.0f} per month. "
            "The true salary for someone with these attributes falls in this "
            "range ~80% of the time (calibrated on held-out data — see "
            "`reports/interval_calibration.csv`)."
        )
        st.caption(
            "Wide ranges signal genuine uncertainty rather than a precise number; "
            "a fairness audit (error parity + counterfactual gender flip) is in "
            "`reports/fairness_*.csv`."
        )
