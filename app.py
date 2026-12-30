
import streamlit as st
import pandas as pd
import joblib

# Load saved model
project_data = joblib.load("telecom_churn_model (1).pkl")

model = project_data["model"]
scaler = project_data["scaler"]
saved_columns = project_data["columns"]
X = project_data["training_features"]
threshold = project_data["threshold"]

# Website title
st.title("Telecom Customer Churn Prediction")

st.write(
    "Enter customer details to predict whether "
    "the customer is likely to leave the telecom company."
)

# Customer inputs
with st.form("customer_form"):

    gender = st.selectbox("Gender", ["Female", "Male"])
    SeniorCitizen = st.selectbox("Senior Citizen", ["No", "Yes"])

    SeniorCitizen = 1 if SeniorCitizen == "Yes" else 0
    Partner = st.selectbox("Partner", ["Yes", "No"])
    Dependents = st.selectbox("Dependents", ["Yes", "No"])

    tenure = st.number_input("Tenure (months)", 0, 100, 12)

    PhoneService = st.selectbox("Phone Service", ["Yes", "No"])
    MultipleLines = st.selectbox(
        "Multiple Lines", ["Yes", "No", "No phone service"]
    )

    InternetService = st.selectbox(
        "Internet Service", ["DSL", "Fiber optic", "No"]
    )

    OnlineSecurity = st.selectbox(
        "Online Security", ["Yes", "No", "No internet service"]
    )
    OnlineBackup = st.selectbox(
        "Online Backup", ["Yes", "No", "No internet service"]
    )
    DeviceProtection = st.selectbox(
        "Device Protection", ["Yes", "No", "No internet service"]
    )
    TechSupport = st.selectbox(
        "Tech Support", ["Yes", "No", "No internet service"]
    )
    StreamingTV = st.selectbox(
        "Streaming TV", ["Yes", "No", "No internet service"]
    )
    StreamingMovies = st.selectbox(
        "Streaming Movies", ["Yes", "No", "No internet service"]
    )

    Contract = st.selectbox(
        "Contract", ["Month-to-month", "One year", "Two year"]
    )
    PaperlessBilling = st.selectbox(
        "Paperless Billing", ["Yes", "No"]
    )
    PaymentMethod = st.selectbox(
        "Payment Method",
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)"
        ]
    )

    MonthlyCharges = st.number_input(
        "Monthly Charges ($)", min_value=0.0, value=70.0
    )
    TotalCharges = st.number_input(
        "Total Charges ($)", min_value=0.0, value=840.0
    )

    submit = st.form_submit_button("Predict Churn")

# Prediction
if submit:

    customer_details = {
        "gender": gender,
        "SeniorCitizen": SeniorCitizen,
        "Partner": Partner,
        "Dependents": Dependents,
        "tenure": tenure,
        "PhoneService": PhoneService,
        "MultipleLines": MultipleLines,
        "InternetService": InternetService,
        "OnlineSecurity": OnlineSecurity,
        "OnlineBackup": OnlineBackup,
        "DeviceProtection": DeviceProtection,
        "TechSupport": TechSupport,
        "StreamingTV": StreamingTV,
        "StreamingMovies": StreamingMovies,
        "Contract": Contract,
        "PaperlessBilling": PaperlessBilling,
        "PaymentMethod": PaymentMethod,
        "MonthlyCharges": MonthlyCharges,
        "TotalCharges": TotalCharges
    }

    customer_df = pd.DataFrame([customer_details])

    combined = pd.concat([X, customer_df], ignore_index=True)

    combined_encoded = pd.get_dummies(
        combined, drop_first=True, dtype=int
    )

    customer_encoded = combined_encoded.iloc[[-1]].reindex(
        columns=saved_columns, fill_value=0
    )

    customer_scaled = scaler.transform(customer_encoded)

    probability = model.predict_proba(customer_scaled)[0]

    prediction = 1 if probability[1] >= threshold else 0

    st.subheader("Prediction Results")

    if prediction == 1:
        st.error("Customer likely to Churn")
    else:
        st.success("Customer likely to Stay")

    st.write(f"No Churn Probability: {probability[0] * 100:.2f}%")
    st.write(f"Churn Probability: {probability[1] * 100:.2f}%")
