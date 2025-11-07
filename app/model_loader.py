# app/model_loader.py
import joblib
import os

MODEL_DIR = "models/"

def load_models():
    try:
        clf_model = joblib.load(os.path.join(MODEL_DIR, "emi_classifier.pkl"))
        reg_model = joblib.load(os.path.join(MODEL_DIR, "emi_regressor.pkl"))
        scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.pkl"))
        return clf_model, reg_model, scaler
    except Exception as e:
        print(f"⚠️ Error loading models: {e}")
        return None, None, None

def predict_eligibility(model, X):
    return model.predict(X)

def predict_max_emi(model, X):
    return model.predict(X)
