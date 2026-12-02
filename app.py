"""PulmoGuard – Lung cancer risk prediction (Flask)."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, render_template, request

BASE = Path(__file__).parent
MODEL_PATH = BASE / "model" / "lungcancer.pkl"
METRICS_PATH = BASE / "model" / "metrics.json"

app = Flask(__name__)

# ---- load the saved package (dict: model, scaler, encoder, categorical_columns, feature_columns)
pkg = joblib.load(MODEL_PATH)
MODEL = pkg["model"]
SCALER = pkg["scaler"]
ENCODER = pkg["encoder"]
CAT_COLS = list(pkg["categorical_columns"])
FEATURES = list(pkg["feature_columns"])
METRICS = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}

LABELS = {
    "age": "Age", "gender": "Gender", "smoking": "Smoking",
    "yellow_fingers": "Yellow fingers", "peer_pressure": "Peer pressure",
    "chronic_disease": "Chronic disease", "fatigue": "Fatigue",
    "wheezing": "Wheezing", "alcohol": "Alcohol consumption",
    "coughing": "Persistent coughing", "shortness_of_breath": "Shortness of breath",
    "swallowing_difficulty": "Swallowing difficulty", "chest_pain": "Chest pain",
}
BINARY = [f for f in FEATURES if f not in ("age", "gender")]


def build_row(data: dict) -> pd.DataFrame:
    """Validate payload and turn it into the model's feature frame (same order as training)."""
    row = {}
    try:
        age = int(float(data.get("age")))
    except (TypeError, ValueError):
        raise ValueError("Please enter a valid age.")
    if not 1 <= age <= 120:
        raise ValueError("Age must be between 1 and 120.")
    row["age"] = age
    gender = str(data.get("gender", "")).strip().upper()[:1]
    if gender not in ("M", "F"):
        raise ValueError("Please select a gender.")
    for f in BINARY:
        v = data.get(f)
        if v in (True, 1, "1", "true", "yes"):
            row[f] = 1
        elif v in (False, 0, "0", "false", "no"):
            row[f] = 0
        else:
            raise ValueError(f"Missing answer for: {LABELS.get(f, f)}.")
    # encode categorical columns exactly as training did (OrdinalEncoder)
    enc = ENCODER.transform(pd.DataFrame({CAT_COLS[0]: [gender]}))
    row[CAT_COLS[0]] = int(enc[0][0])
    return pd.DataFrame([row])[FEATURES]


def predict(df: pd.DataFrame) -> dict:
    X = SCALER.transform(df) if SCALER is not None else df.values
    pred = int(MODEL.predict(X)[0])
    prob = float(MODEL.predict_proba(X)[0][1]) if hasattr(MODEL, "predict_proba") else float(pred)
    factors = []
    if hasattr(MODEL, "coef_"):
        contrib = MODEL.coef_[0] * np.asarray(X)[0]
        for f, c in zip(FEATURES, contrib):
            factors.append({"feature": f, "label": LABELS.get(f, f), "impact": float(c), "value": int(df.iloc[0][f])})
        factors.sort(key=lambda d: abs(d["impact"]), reverse=True)
        top = max((abs(d["impact"]) for d in factors), default=1) or 1
        for d in factors:
            d["weight"] = round(abs(d["impact"]) / top, 3)
            d["direction"] = "increases" if d["impact"] > 0 else "decreases"
        factors = [d for d in factors if abs(d["impact"]) > 0.05][:6]
    level = "Low" if prob < 0.30 else "Moderate" if prob < 0.65 else "High"
    return {"prediction": pred, "probability": round(prob * 100, 1), "risk_level": level,
            "factors": factors}


@app.get("/")
def index():
    return render_template("index.html", metrics=METRICS)


@app.get("/api/info")
def info():
    return jsonify({"features": FEATURES, "metrics": METRICS,
                    "model": type(MODEL).__name__})


@app.post("/api/predict")
def api_predict():
    data = request.get_json(silent=True) or {}
    try:
        return jsonify({"ok": True, **predict(build_row(data))})
    except ValueError as e:
        return jsonify({"ok": False, "error": str(e)}), 400
    except Exception:
        app.logger.exception("prediction failed")
        return jsonify({"ok": False, "error": "Prediction failed. Please try again."}), 500


if __name__ == "__main__":
    app.run(debug=True, port=5000)
