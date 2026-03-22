import os
import time
import random
import numpy as np
import xgboost as xgb
from dotenv import load_dotenv
from models import ThreatState

load_dotenv()
MODEL_PATH = os.getenv("MODEL_PATH", "models/fusion_model.json")

class MockModel:
    def predict_proba(self, X):
        return [np.random.random()]

def load_model():
    try:
        if os.path.exists(MODEL_PATH):
            model = xgb.XGBClassifier()
            model.load_model(MODEL_PATH)
            return model
    except Exception as e:
        print(f"Could not load XGBoost model from {MODEL_PATH}, falling back to MockModel: {e}")
    return MockModel()

fusion_model = load_model()

def build_feature_vector(acoustic_readings, rf_readings, pir_readings):
    # 5 acoustic probs (averaged across nodes)
    if acoustic_readings:
        probs = [np.array(r.probabilities) for r in acoustic_readings.values()]
        avg_acoustic = np.mean(probs, axis=0).tolist()
    else:
        avg_acoustic = [0.0, 0.0, 0.0, 0.0, 0.0]
        
    # RF human proxy (normalized device count)
    if rf_readings:
        total_devices = sum(r.devices_detected for r in rf_readings.values())
        rf_human_proxy = min(total_devices / 10.0, 1.0)
    else:
        rf_human_proxy = 0.0
        
    # PIR bool
    pir_bool = float(any(r.motion_detected for r in pir_readings.values()))
    
    # distance_m (min distance reported)
    if pir_readings:
        distance_m = min(r.distance_m for r in pir_readings.values())
    else:
        distance_m = 10.0  # max

    # time_of_day (normalized 0-1)
    current_hour = time.localtime().tm_hour
    current_minute = time.localtime().tm_min
    time_of_day = (current_hour * 60 + current_minute) / 1440.0
    
    # acoustic_rf_agreement score
    human_prob = avg_acoustic[1]
    acoustic_rf_agreement = 1.0 - abs(human_prob - rf_human_proxy)
    
    features = avg_acoustic + [rf_human_proxy, pir_bool, distance_m, time_of_day, acoustic_rf_agreement]
    return np.array([features])

def run_fusion(feature_vector, active_nodes) -> ThreatState:
    global fusion_model
    try:
        proba = fusion_model.predict_proba(feature_vector)[0]
        if isinstance(proba, np.ndarray) and len(proba) > 1:
            confidence = float(proba[1]) # assuming class 1 is threat
        elif isinstance(proba, np.ndarray) and len(proba) == 1:
            confidence = float(proba[0])
        else:
            confidence = float(proba)
    except Exception as e:
        # Fallback if mock
        confidence = float(np.random.random())

    # apply thresholds
    if confidence > 0.90:
        level = "ALARM"
        verdict = "CRITICAL_THREAT"
    elif confidence > 0.75:
        level = "ALERT"
        verdict = "HIGH_PROBABILITY_THREAT"
    elif confidence > 0.55:
        level = "WATCH"
        verdict = "SUSPICIOUS_ACTIVITY"
    else:
        level = "CLEAR"
        verdict = "ALL_CLEAR"

    # trigger YOLO if level is WATCH above, ALERT/ALARM or UNCERTAIN (0.4 - 0.6)
    trigger_yolo = level in ("ALERT", "ALARM") or (0.4 < confidence < 0.6)

    return ThreatState(
        verdict=verdict,
        confidence=confidence,
        level=level,
        trigger_yolo=trigger_yolo,
        active_nodes=list(active_nodes),
        timestamp=time.time()
    )
