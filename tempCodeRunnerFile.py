import joblib
import numpy as np

def predict_sleep_stages(features):
    model = joblib.load('sleep_xgb_real_labels.pkl')
    scaler = joblib.load('scaler_real.pkl')
    features_scaled = scaler.transform(features)
    return model.predict(features_scaled)
