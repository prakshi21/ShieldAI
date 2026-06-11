import os
import json
import joblib
import pandas as pd
from flask import Flask, render_template, request, jsonify

from src.predict import predict_single_transaction

app = Flask(__name__)

# Constants
MODEL_PATH = "models/best_model.pkl"
SCALER_PATH = "models/scaler.pkl"
COMPARISON_PATH = "models/model_comparison.json"
CLASSIFICATION_REPORT_PATH = "static/classification_report.json"
LOG_FILE_PATH = "data/prediction_logs.json"

def get_fallback_stats():
    """Returns baseline statistics of the Credit Card Fraud dataset to avoid reloading 150MB files."""
    return {
        "total_records": 284807,
        "legitimate_count": 284315,
        "fraudulent_count": 492,
        "fraud_percentage": 0.172,
        "average_amount": 88.35,
        "max_amount": 25691.16,
        "average_fraud_amount": 122.21
    }

@app.route('/')
def index():
    """Renders the dashboard UI."""
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    """
    Accepts JSON transaction details and returns prediction.
    Expected keys: Time, Amount, V1, V2, ..., V28
    """
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data provided"}), 400
            
        # Ensure model is trained
        if not os.path.exists(MODEL_PATH) or not os.path.exists(SCALER_PATH):
            return jsonify({
                "error": "Model files not found. The model is currently training or needs to be trained."
            }), 503
            
        # Run prediction
        result = predict_single_transaction(data, model_path=MODEL_PATH, scaler_path=SCALER_PATH)
        return jsonify(result)
        
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/logs', methods=['GET'])
def get_logs():
    """Retrieves historical prediction logs from the JSON file."""
    if not os.path.exists(LOG_FILE_PATH):
        return jsonify([])
        
    try:
        with open(LOG_FILE_PATH, 'r') as f:
            logs = json.load(f)
        return jsonify(logs)
    except Exception as e:
        return jsonify({"error": str(e)}), 500

@app.route('/api/analytics', methods=['GET'])
def get_analytics():
    """Returns dataset summary statistics and model comparisons."""
    analytics = {}
    
    # 1. Dataset stats
    analytics["dataset"] = get_fallback_stats()
    
    # 2. Model performance comparisons
    if os.path.exists(COMPARISON_PATH):
        try:
            with open(COMPARISON_PATH, 'r') as f:
                analytics["models"] = json.load(f)
        except Exception:
            analytics["models"] = {}
    else:
        analytics["models"] = {}
        
    # 3. Best model name
    best_model_name = "N/A"
    if os.path.exists(COMPARISON_PATH):
        try:
            with open(COMPARISON_PATH, 'r') as f:
                models = json.load(f)
                best_name = max(models, key=lambda k: models[k].get("PR-AUC", 0.0))
                best_model_name = best_name
        except Exception:
            pass
    analytics["best_model_name"] = best_model_name
    
    # 4. Classification report details
    if os.path.exists(CLASSIFICATION_REPORT_PATH):
        try:
            with open(CLASSIFICATION_REPORT_PATH, 'r') as f:
                analytics["classification_report"] = json.load(f)
        except Exception:
            analytics["classification_report"] = {}
    else:
        analytics["classification_report"] = {}
        
    return jsonify(analytics)

if __name__ == '__main__':
    # Run server locally on port 5000
    app.run(debug=True, host='0.0.0.0', port=5000)
