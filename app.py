
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import time

from monitoring import record_performance
from logger import log_info, log_error

app = Flask(__name__)

# Load trained model
model = joblib.load("models/churn_model.pkl")
model_columns = joblib.load("models/model_columns.pkl")


@app.route("/")
def home():
    return "Customer Churn Prediction API is running!"


@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not isinstance(data, dict) or not data:
            return jsonify({"error": "Please provide valid JSON data"}), 400

        input_data = pd.DataFrame([data])
        input_data = input_data[model_columns]

        # Measure prediction time
        start_time = time.perf_counter()

        prediction = model.predict(input_data)[0]

        end_time = time.perf_counter()
        duration_ms = (end_time - start_time) * 1000

        # Record performance
        record_performance(duration_ms, prediction)

        result = "Yes" if prediction == 1 else "No"

        log_info(f"Prediction completed: {result}")

        return jsonify({
            "churn_prediction": result,
            "prediction_time_ms": round(duration_ms, 2)
        })

    except Exception as e:
        log_error(f"Prediction failed: {str(e)}")
        return jsonify({"error": str(e)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
