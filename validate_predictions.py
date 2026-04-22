import os

import joblib
import pandas as pd


MODEL_PATH = os.path.join("artifacts", "traffic_rf_model.joblib")
ENCODER_PATH = os.path.join("artifacts", "label_encoder.joblib")


def generate_inputs_for_hour(hour: int):
    if 7 <= hour <= 10 or 17 <= hour <= 20:
        vehicle_count, avg_speed = 120, 20
    elif 11 <= hour <= 16:
        vehicle_count, avg_speed = 80, 35
    else:
        vehicle_count, avg_speed = 40, 55

    return {
        "latitude": 13.0003,
        "longitude": 80.2667,
        "hour": hour,
        "day_type": 0,
        "vehicle_count": vehicle_count,
        "avg_speed": avg_speed,
    }


def main():
    if not os.path.exists(MODEL_PATH) or not os.path.exists(ENCODER_PATH):
        raise FileNotFoundError("Model artifacts missing. Run train_model.py first.")

    model = joblib.load(MODEL_PATH)
    encoder = joblib.load(ENCODER_PATH)

    test_hours = [2, 9, 14, 18, 23]
    predicted_levels = []

    print("Validation predictions across different times:")
    for hr in test_hours:
        sample = generate_inputs_for_hour(hr)
        X = pd.DataFrame([sample])
        pred_encoded = model.predict(X)[0]
        pred_label = encoder.inverse_transform([pred_encoded])[0]

        probs = model.predict_proba(X)[0]
        prob_map = {cls: float(p) for cls, p in zip(encoder.classes_, probs)}

        predicted_levels.append(pred_label)
        print(f"Hour {hr:02d} -> {pred_label} | Probabilities: {prob_map}")

    unique_preds = sorted(set(predicted_levels))
    print(f"Unique predicted classes from validation cases: {unique_preds}")


if __name__ == "__main__":
    main()
