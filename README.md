# Smart Traffic Prediction and Congestion Management System

This project is a complete end-to-end traffic congestion prediction demo for a college project.
It includes:

- Machine Learning model training with Python and scikit-learn
- Backend prediction API with Flask
- Frontend user interface with Streamlit
- Render-ready Flask deployment entrypoint

## Project Structure

- `data/generate_dataset.py`: Generates demo dataset and saves Excel file
- `data/traffic_data.xlsx`: Excel dataset used for training (generated)
- `train_model.py`: Trains `RandomForestClassifier`, prints metrics, saves model and encoder
- `app.py`: Render-ready Flask API with `POST /predict`
- `traffic_model.pkl`: Trained model artifact for Render deployment
- `target_encoder.pkl`: Label encoder artifact for Render deployment
- `api.py`: Existing Flask API helper with extended routes
- `streamlit_app.py`: Streamlit frontend app
- `validate_predictions.py`: Validation script for multiple time cases and probabilities
- `artifacts/`: Stores trained model and label encoder (generated)

## Dataset Columns

- latitude
- longitude
- hour
- day_type (0 = weekday, 1 = weekend)
- vehicle_count
- avg_speed
- congestion_level (Low, Medium, High)

## Setup

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Generate dataset (Excel):

```bash
python data/generate_dataset.py
```

3. Train model:

```bash
python train_model.py
```

4. Validate predictions:

```bash
python validate_predictions.py
```

5. Run Flask API (terminal 1):

```bash
python api.py
```

6. Run Streamlit app (terminal 2):

```bash
streamlit run streamlit_app.py
```

## Render Deployment

Use these settings when creating a Render Web Service:

- Build Command: `pip install -r requirements.txt`
- Start Command: `python app.py`
- Environment: Python 3

Make sure these files exist at the project root before deploying:

- `app.py`
- `traffic_model.pkl`
- `target_encoder.pkl`
- `requirements.txt`

The API accepts `POST /predict` with JSON input and returns:

```json
{
  "congestion_level": "Low"
}
```

If you test from Flutter or another frontend, send the required JSON fields and check the response JSON for `congestion_level`.

## API Contract

### Endpoint

`POST /predict`

### Input JSON

```json
{
  "latitude": 13.0003,
  "longitude": 80.2667,
  "hour": 9,
  "day_type": 0,
  "vehicle_count": 120,
  "avg_speed": 20
}
```

### Output JSON

```json
{
  "congestion_level": "High",
  "prediction_probabilities": {
    "High": 0.91,
    "Low": 0.03,
    "Medium": 0.06
  }
}
```

## Frontend Logic

User provides:
- Source location
- Destination location
- Hour

Internally generated:
- `vehicle_count` and `avg_speed` from hour-based rules
- `day_type` from current day (weekday/weekend)

Result display:
- Low -> Green -> Smooth Traffic
- Medium -> Yellow -> Moderate Traffic
- High -> Red -> Heavy Traffic
