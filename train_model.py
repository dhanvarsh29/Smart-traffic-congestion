import os

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


FEATURES = [
    "latitude",
    "longitude",
    "hour",
    "day_type",
    "vehicle_count",
    "avg_speed",
]
TARGET = "congestion_level"


def main():
    data_path = os.path.join("data", "traffic_data.xlsx")
    model_path = os.path.join("artifacts", "traffic_rf_model.joblib")
    encoder_path = os.path.join("artifacts", "label_encoder.joblib")

    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run data/generate_dataset.py first."
        )

    df = pd.read_excel(data_path)

    missing_cols = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    X = df[FEATURES]
    y_raw = df[TARGET]

    encoder = LabelEncoder()
    y = encoder.fit_transform(y_raw)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        class_weight="balanced",
        random_state=42,
    )
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy:.4f}")
    print("Classification Report:")
    print(
        classification_report(
            y_test,
            y_pred,
            target_names=encoder.classes_,
            zero_division=0,
        )
    )

    predicted_class_names = set(encoder.inverse_transform(sorted(set(y_pred))))
    expected_classes = set(encoder.classes_)
    if predicted_class_names == expected_classes:
        print("Validation: Model predicts all 3 classes (Low, Medium, High).")
    else:
        print(
            "Validation Warning: Not all classes predicted on test split.",
            f"Predicted: {sorted(predicted_class_names)}",
        )

    # Print sample prediction probabilities for validation/demo.
    sample_probabilities = model.predict_proba(X_test.head(5))
    print("Sample prediction probabilities (first 5 test rows):")
    for idx, probs in enumerate(sample_probabilities, start=1):
        prob_map = {cls: float(p) for cls, p in zip(encoder.classes_, probs)}
        print(f"Row {idx}: {prob_map}")

    os.makedirs("artifacts", exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(encoder, encoder_path)

    print(f"Model saved to: {model_path}")
    print(f"Label encoder saved to: {encoder_path}")


if __name__ == "__main__":
    main()
