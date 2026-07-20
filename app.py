"""
app.py

Streamlit app for live churn prediction.
Run with: streamlit run app.py
"""

import os
import joblib
import pandas as pd
import streamlit as st

MODEL_DIR = "models"

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉")


@st.cache_resource
def load_artifacts():
    model = joblib.load(os.path.join(MODEL_DIR, "churn_model.pkl"))
    encoders = joblib.load(os.path.join(MODEL_DIR, "encoders.pkl"))
    feature_columns = joblib.load(os.path.join(MODEL_DIR, "feature_columns.pkl"))
    return model, encoders, feature_columns


st.title("📉 Customer Churn Predictor")
st.write(
    "Enter a customer's details below to estimate the probability that "
    "they will churn (cancel their service)."
)

if not os.path.exists(os.path.join(MODEL_DIR, "churn_model.pkl")):
    st.error(
        "No trained model found. Run `python src/train_model.py` first "
        "to generate models/churn_model.pkl."
    )
    st.stop()

model, encoders, feature_columns = load_artifacts()

# --- Input form ---
col1, col2 = st.columns(2)

with col1:
    gender = st.selectbox("Gender", ["Male", "Female"])
    senior_citizen = st.selectbox("Senior Citizen", [0, 1])
    partner = st.selectbox("Has Partner", ["Yes", "No"])
    dependents = st.selectbox("Has Dependents", ["Yes", "No"])
    tenure = st.slider("Tenure (months)", 0, 72, 12)
    contract = st.selectbox("Contract", ["Month-to-month", "One year", "Two year"])
    monthly_charges = st.number_input("Monthly Charges", 0.0, 200.0, 70.0)

with col2:
    internet_service = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )
    online_security = st.selectbox("Online Security", ["Yes", "No", "No internet service"])
    tech_support = st.selectbox("Tech Support", ["Yes", "No", "No internet service"])
    payment_method = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
    )
    paperless_billing = st.selectbox("Paperless Billing", ["Yes", "No"])
    total_charges = st.number_input("Total Charges", 0.0, 10000.0, monthly_charges * tenure)

if st.button("Predict Churn Risk"):
    # Build a single-row dataframe matching training feature format.
    # Any columns not collected above default to a common category
    # ("No") to keep this demo simple — extend the form for production use.
    raw_input = {col: "No" for col in [
        "gender", "SeniorCitizen", "Partner", "Dependents", "tenure",
        "PhoneService", "MultipleLines", "InternetService", "OnlineSecurity",
        "OnlineBackup", "DeviceProtection", "TechSupport", "StreamingTV",
        "StreamingMovies", "Contract", "PaperlessBilling", "PaymentMethod",
        "MonthlyCharges", "TotalCharges",
    ]}

    raw_input.update({
        "gender": gender,
        "SeniorCitizen": senior_citizen,
        "Partner": partner,
        "Dependents": dependents,
        "tenure": tenure,
        "Contract": contract,
        "MonthlyCharges": monthly_charges,
        "TotalCharges": total_charges,
        "InternetService": internet_service,
        "OnlineSecurity": online_security,
        "TechSupport": tech_support,
        "PaymentMethod": payment_method,
        "PaperlessBilling": paperless_billing,
    })

    input_df = pd.DataFrame([raw_input])
    input_df["avg_monthly_spend"] = input_df["TotalCharges"] / input_df["tenure"].replace(0, 1)
    input_df["tenure_bucket"] = pd.cut(
        input_df["tenure"], bins=[0, 12, 24, 48, 60, 100],
        labels=["0-1yr", "1-2yr", "2-4yr", "4-5yr", "5yr+"],
    )

    for col, le in encoders.items():
        if col in input_df.columns:
            input_df[col] = input_df[col].astype(str).apply(
                lambda x: x if x in le.classes_ else le.classes_[0]
            )
            input_df[col] = le.transform(input_df[col])

    input_df = input_df.reindex(columns=feature_columns, fill_value=0)

    prob = model.predict_proba(input_df)[0][1]

    st.subheader("Result")
    st.metric("Churn Probability", f"{prob * 100:.1f}%")

    if prob > 0.5:
        st.error("⚠️ High risk of churn — consider a retention offer.")
    else:
        st.success("✅ Low risk of churn.")
