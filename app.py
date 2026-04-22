import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request
from flask_cors import CORS


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "traffic_model.pkl")
ENCODER_PATH = os.path.join(BASE_DIR, "target_encoder.pkl")
FEATURES = [
    "latitude",
    "longitude",
    "hour",
    "day_type",
    "vehicle_count",
    "avg_speed",
]

app = Flask(__name__)
CORS(app)


if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
    raise FileNotFoundError(
        "Trained artifacts are missing. Expected traffic_model.pkl and target_encoder.pkl."
    )

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)


@app.get("/")
def index():
    return jsonify(
        {
            "message": "Smart Traffic Prediction API is running",
            "available_routes": ["/", "/health", "/predict"],
        }
    )


@app.get("/health")
def health():
    return jsonify({"status": "ok"})


@app.post("/predict")
def predict():
    payload = request.get_json(silent=True)
    if payload is None:
        return jsonify({"error": "Invalid or missing JSON payload"}), 400

    missing = [key for key in FEATURES if key not in payload]
    if missing:
        return jsonify({"error": f"Missing fields: {missing}"}), 400

    try:
        row = {feature: payload[feature] for feature in FEATURES}
        input_df = pd.DataFrame([row], columns=FEATURES)

        pred_encoded = model.predict(input_df)[0]
        pred_label = encoder.inverse_transform([pred_encoded])[0]

        return jsonify({"congestion_level": pred_label})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
