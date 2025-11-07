# app/utils.py
import pandas as pd

def preprocess_input(input_df, scaler):
    """
    Preprocess input dataframe using the scaler.
    """
    # Ensure the columns are in the same order as training (10 features)
    feature_cols = [
        "age",
        "monthly_salary",
        "credit_score",
        "existing_loans",
        "current_emi_amount",
        "family_size",
        "dependents",
        "bank_balance",
        "emergency_fund",
        "requested_amount"
    ]
    features = input_df[feature_cols].values
    features_scaled = scaler.transform(features)
    return features_scaled
