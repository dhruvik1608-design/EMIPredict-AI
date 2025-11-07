# app/streamlit_app.py
import streamlit as st
import pandas as pd
from model_loader import load_models, predict_eligibility, predict_max_emi
from utils import preprocess_input

st.set_page_config(page_title="EMIPredict AI", page_icon="💰", layout="centered")
st.title("💰 EMIPredict AI - Financial Risk Assessment Platform")

# Load models
clf_model, reg_model, scaler = load_models()

if clf_model is None or reg_model is None or scaler is None:
    st.error("Error loading models. Please check your models folder.")
    st.stop()

# User Inputs
st.header("📝 Predict EMI Eligibility & Maximum EMI")

age = st.number_input("Age", 18, 70, 30)
monthly_salary = st.number_input("Monthly Salary (INR)", 5000, 500000, 50000)
credit_score = st.slider("Credit Score", 300, 850, (300, 850))
existing_loans = st.number_input("Existing Loans", 0, 10, 1)
current_emi_amount = st.number_input("Current EMI Amount (INR)", 0, 50000, 5000)
family_size = st.number_input("Family Size", 1, 10, 3)
dependents = st.number_input("Dependents", 0, 10, 1)
bank_balance = st.number_input("Bank Balance (INR)", 0, 1000000, 20000)
emergency_fund = st.number_input("Emergency Fund (INR)", 0, 500000, 10000)
requested_amount = st.number_input("Requested EMI Amount (INR)", 1000, 50000, 20000)

input_dict = {
    "age": [age],
    "monthly_salary": [monthly_salary],
    "credit_score": [credit_score[1]],  # use max of slider
    "existing_loans": [existing_loans],
    "current_emi_amount": [current_emi_amount],
    "family_size": [family_size],
    "dependents": [dependents],
    "bank_balance": [bank_balance],
    "emergency_fund": [emergency_fund],
    "requested_amount": [requested_amount]
}

input_df = pd.DataFrame(input_dict)
X = preprocess_input(input_df, scaler)

# Predictions
if st.button("Predict EMI Eligibility & Max EMI"):
    eligibility = predict_eligibility(clf_model, X)[0]
    max_emi = predict_max_emi(reg_model, X)[0]
    
    st.subheader("✅ Prediction Results")
    st.write(f"**EMI Eligibility:** {eligibility}")
    st.write(f"**Maximum Safe Monthly EMI (INR):** {int(max_emi)}")
