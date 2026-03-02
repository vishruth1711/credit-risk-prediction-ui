import streamlit as st
import pandas as pd
import joblib
import shap
import matplotlib.pyplot as plt

# -----------------------------
# Load Saved Pipeline Model
# -----------------------------
model = joblib.load("credit_risk_model.pkl")

st.set_page_config(page_title="Credit Risk Prediction", layout="wide")

st.title("💳 Credit Risk Prediction System")
st.markdown("AI-Based Credit Risk Evaluation with Explainability")

# -----------------------------
# Sidebar Inputs
# -----------------------------
st.sidebar.header("Applicant Details")

Status = st.sidebar.selectbox("Checking Account Status",
                              ["A11", "A12", "A13", "A14"])

Duration = st.sidebar.slider("Loan Duration (Months)", 4, 72, 12)

CreditHistory = st.sidebar.selectbox("Credit History",
                                     ["A30", "A31", "A32", "A33", "A34"])

Purpose = st.sidebar.selectbox("Loan Purpose",
                               ["A40", "A41", "A42", "A43", "A44",
                                "A45", "A46", "A47", "A48", "A49", "A410"])

CreditAmount = st.sidebar.number_input("Credit Amount", 250, 20000, 5000)

Savings = st.sidebar.selectbox("Savings Account",
                               ["A61", "A62", "A63", "A64", "A65"])

Employment = st.sidebar.selectbox("Employment Duration",
                                  ["A71", "A72", "A73", "A74", "A75"])

InstallmentRate = st.sidebar.slider("Installment Rate (%)", 1, 4, 2)

OtherDebtors = st.sidebar.selectbox("Other Debtors",
                                    ["A101", "A102", "A103"])

Residence = st.sidebar.slider("Years at Residence", 1, 4, 2)

Property = st.sidebar.selectbox("Property",
                                ["A121", "A122", "A123", "A124"])

Age = st.sidebar.slider("Age", 18, 75, 30)

OtherInstallmentPlans = st.sidebar.selectbox("Other Installment Plans",
                                            ["A141", "A142", "A143"])

Housing = st.sidebar.selectbox("Housing",
                               ["A151", "A152", "A153"])

ExistingCredits = st.sidebar.slider("Existing Credits", 1, 4, 1)

Job = st.sidebar.selectbox("Job",
                          ["A171", "A172", "A173", "A174"])

Dependents = st.sidebar.slider("Dependents", 1, 2, 1)

Telephone = st.sidebar.selectbox("Telephone",
                                 ["A191", "A192"])

ForeignWorker = st.sidebar.selectbox("Foreign Worker",
                                     ["A201", "A202"])

Gender = st.sidebar.selectbox("Gender", ["Male", "Female"])

# -----------------------------
# Create Input DataFrame
# -----------------------------
input_data = pd.DataFrame([{
    "Status": Status,
    "Duration": Duration,
    "CreditHistory": CreditHistory,
    "Purpose": Purpose,
    "CreditAmount": CreditAmount,
    "Savings": Savings,
    "Employment": Employment,
    "InstallmentRate": InstallmentRate,
    "OtherDebtors": OtherDebtors,
    "Residence": Residence,
    "Property": Property,
    "Age": Age,
    "OtherInstallmentPlans": OtherInstallmentPlans,
    "Housing": Housing,
    "ExistingCredits": ExistingCredits,
    "Job": Job,
    "Dependents": Dependents,
    "Telephone": Telephone,
    "ForeignWorker": ForeignWorker,
    "Gender": Gender
}])

# -----------------------------
# Prediction Button
# -----------------------------
if st.button("Predict Credit Risk"):

    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    st.subheader("Prediction Result")

    if prediction == 1:
        st.success("✅ Good Credit Risk")
    else:
        st.error("❌ High Credit Risk")

    st.write(f"Probability of Good Credit: {probability:.2f}")

    # -----------------------------
    # SHAP Explainability
    # -----------------------------
    st.subheader("🔍 Explainability (SHAP)")

    # Extract trained XGBoost model inside pipeline
    xgb_model = model.named_steps["model"]
    preprocessor = model.named_steps["preprocessor"]

    transformed_data = preprocessor.transform(input_data)

    explainer = shap.TreeExplainer(xgb_model)
    shap_values = explainer.shap_values(transformed_data)

    fig, ax = plt.subplots()
    shap.force_plot(
        explainer.expected_value,
        shap_values,
        transformed_data,
        matplotlib=True,
        show=False
    )
    st.pyplot(fig)

    # -----------------------------
    # Fairness Notice
    # -----------------------------
    st.subheader("⚖ Fairness Note")
    st.info("Group fairness evaluation is performed at system level during model validation.")