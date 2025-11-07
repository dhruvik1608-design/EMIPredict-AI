# app/create_dummy_models.py
import os
import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.preprocessing import StandardScaler

MODEL_DIR = "models/"
os.makedirs(MODEL_DIR, exist_ok=True)

# Generate dummy data with 10 features
X = np.random.rand(1000, 10)
y_class = np.random.randint(0, 3, 1000)  # 3 classes
y_reg = np.random.rand(1000) * 50000      # EMI amount

# Classification model
clf = RandomForestClassifier()
clf.fit(X, y_class)
joblib.dump(clf, os.path.join(MODEL_DIR, "emi_classifier.pkl"))

# Regression model
reg = RandomForestRegressor()
reg.fit(X, y_reg)
joblib.dump(reg, os.path.join(MODEL_DIR, "emi_regressor.pkl"))

# Scaler
scaler = StandardScaler()
scaler.fit(X)
joblib.dump(scaler, os.path.join(MODEL_DIR, "scaler.pkl"))

print("✅ Dummy models and scaler created in 'models/' folder")
