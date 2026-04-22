import os
import random

import numpy as np
import pandas as pd


LOCATIONS = {
    "Adyar": (13.0067, 80.2570),
    "Besant Nagar": (13.0003, 80.2667),
    "IIT Madras": (12.9916, 80.2337),
    "Thiruvanmiyur": (12.9830, 80.2594),
}


def compute_traffic_features(hour: int, day_type: int):
    """Generate vehicle_count and avg_speed from hour/day_type with mild randomness."""
    if hour in range(7, 11) or hour in range(17, 21):
        base_vehicle, base_speed = 120, 20
    elif hour in range(11, 17):
        base_vehicle, base_speed = 80, 35
    else:
        base_vehicle, base_speed = 40, 55

    # Weekend usually has lighter traffic.
    if day_type == 1:
        base_vehicle = int(base_vehicle * 0.85)
        base_speed = int(base_speed * 1.1)

    vehicle_count = int(np.clip(np.random.normal(base_vehicle, 12), 10, 180))
    avg_speed = int(np.clip(np.random.normal(base_speed, 6), 10, 80))
    return vehicle_count, avg_speed


def assign_congestion_level(vehicle_count: int, avg_speed: int):
    """Rule-based class assignment to ensure all target labels are represented."""
    score = vehicle_count - (1.8 * avg_speed)

    if score >= 85 or (vehicle_count >= 120 and avg_speed <= 24):
        return "High"
    if score >= 35 or (vehicle_count >= 70 and avg_speed <= 40):
        return "Medium"
    return "Low"


def generate_dataset(num_rows: int = 1600):
    rows = []
    location_names = list(LOCATIONS.keys())

    for _ in range(num_rows):
        loc = random.choice(location_names)
        lat, lon = LOCATIONS[loc]

        latitude = lat + np.random.uniform(-0.003, 0.003)
        longitude = lon + np.random.uniform(-0.003, 0.003)

        hour = random.randint(0, 23)
        day_type = 1 if random.random() < 0.28 else 0
        vehicle_count, avg_speed = compute_traffic_features(hour, day_type)
        congestion_level = assign_congestion_level(vehicle_count, avg_speed)

        rows.append(
            {
                "latitude": round(latitude, 6),
                "longitude": round(longitude, 6),
                "hour": hour,
                "day_type": day_type,
                "vehicle_count": vehicle_count,
                "avg_speed": avg_speed,
                "congestion_level": congestion_level,
            }
        )

    return pd.DataFrame(rows)


def main():
    df = generate_dataset(num_rows=1600)

    os.makedirs("data", exist_ok=True)
    output_path = os.path.join("data", "traffic_data.xlsx")
    df.to_excel(output_path, index=False)

    print(f"Dataset saved to: {output_path}")
    print("Class distribution:")
    print(df["congestion_level"].value_counts())


if __name__ == "__main__":
    main()
