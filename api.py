import os

import joblib
import pandas as pd
from flask import Flask, jsonify, request


MODEL_PATH = os.path.join("artifacts", "traffic_rf_model.joblib")
ENCODER_PATH = os.path.join("artifacts", "label_encoder.joblib")
FEATURES = [
    "latitude",
    "longitude",
    "hour",
    "day_type",
    "vehicle_count",
    "avg_speed",
]

app = Flask(__name__)


if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
    raise FileNotFoundError(
        "Trained artifacts are missing. Run train_model.py before starting the API."
    )

model = joblib.load(MODEL_PATH)
encoder = joblib.load(ENCODER_PATH)


@app.get("/")
def index():
    return jsonify(
        {
            "message": "Traffic Prediction API is running",
            "available_routes": ["/", "/health", "/predict", "/routes"],
            "usage": {"predict_method": "POST", "predict_path": "/predict"},
        }
    )


@app.get("/routes")
def list_routes():
    routes = sorted(
        {
            "path": rule.rule,
            "methods": sorted(
                method for method in rule.methods if method not in {"HEAD", "OPTIONS"}
            ),
            "endpoint": rule.endpoint,
        }
        for rule in app.url_map.iter_rules()
    )
    return jsonify({"routes": routes})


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

        probabilities = model.predict_proba(input_df)[0]
        class_probabilities = {
            cls_name: float(prob)
            for cls_name, prob in zip(encoder.classes_, probabilities)
        }

        return jsonify(
            {
                "congestion_level": pred_label,
                "prediction_probabilities": class_probabilities,
            }
        )
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
