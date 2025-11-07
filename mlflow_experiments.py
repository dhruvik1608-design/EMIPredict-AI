import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import accuracy_score, classification_report, mean_squared_error, r2_score
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from xgboost import XGBClassifier, XGBRegressor
import pickle
import os

# Load dataset
df = pd.read_csv("data/sample_emi_data.csv")

# Encode categorical variables
cat_cols = ['gender','marital_status','education','employment_type','company_type','house_type','emi_scenario']
for c in cat_cols:
    df[c] = LabelEncoder().fit_transform(df[c])

# Drop target leakage variables
features = df.drop(['emi_eligibility','max_monthly_emi'], axis=1)
target_class = df['emi_eligibility']
target_reg = df['max_monthly_emi']

# Classification: encode target
target_class = LabelEncoder().fit_transform(target_class)

X_train, X_test, y_train_c, y_test_c = train_test_split(features, target_class, test_size=0.2, random_state=42)
X_train_r, X_test_r, y_train_r, y_test_r = train_test_split(features, target_reg, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
X_train_r = scaler.fit_transform(X_train_r)
X_test_r = scaler.transform(X_test_r)

mlflow.set_experiment("EMIPredict_AI")

# ---------- Classification ----------
class_models = {
    "LogisticRegression": LogisticRegression(max_iter=1000),
    "RandomForest": RandomForestClassifier(),
    "XGBoost": XGBClassifier(eval_metric='mlogloss')
}

best_acc = 0
best_class_model = None

for name, model in class_models.items():
    with mlflow.start_run(run_name=name + "_Classification"):
        model.fit(X_train, y_train_c)
        preds = model.predict(X_test)
        acc = accuracy_score(y_test_c, preds)
        mlflow.log_metric("accuracy", acc)
        mlflow.sklearn.log_model(model, name)
        if acc > best_acc:
            best_acc = acc
            best_class_model = model

pickle.dump(best_class_model, open("models/best_classification_model.pkl", "wb"))

# ---------- Regression ----------
reg_models = {
    "LinearRegression": LinearRegression(),
    "RandomForestRegressor": RandomForestRegressor(),
    "XGBRegressor": XGBRegressor()
}

best_r2 = 0
best_reg_model = None

for name, model in reg_models.items():
    with mlflow.start_run(run_name=name + "_Regression"):
        model.fit(X_train_r, y_train_r)
        preds = model.predict(X_test_r)
        rmse = np.sqrt(mean_squared_error(y_test_r, preds))
        r2 = r2_score(y_test_r, preds)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2", r2)
        mlflow.sklearn.log_model(model, name)
        if r2 > best_r2:
            best_r2 = r2
            best_reg_model = model

pickle.dump(best_reg_model, open("models/best_regression_model.pkl", "wb"))

print("✅ Models trained and saved successfully!")
