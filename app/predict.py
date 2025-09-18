import joblib
import pandas as pd
from train import FeatureEngineer # Importing FeatureEngineer from train.py

# Load Model and background(DataFrame)
_model = joblib.load("app/model.pkl")
_bg = joblib.load("app/background.pkl")


def predict_single(payload: dict) -> dict:
    X = pd.DataFrame([payload])
    prob = float(_model.predict_proba(X)[:,1][0])
    return {"risk_score": prob, "is_high_risk": prob >= 0.5}

def predict_batch(payload_list: list) -> list:
    X = pd.DataFrame(payload_list)
    probs = _model.predict_proba(X)[:,1]
    return [{"risk_score": float(p), "is_high_risk": float(p) >= 0.5} for p in probs]

# Try loading the model and catch any errors
try:
    _model = joblib.load("app/model.pkl")
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")