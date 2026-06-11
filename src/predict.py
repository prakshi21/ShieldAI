import os
import datetime
import json
import joblib
import pandas as pd
import numpy as np

from src.feature_engineering import engineer_features
from src.explain import explain_transaction

LOG_FILE_PATH = "data/prediction_logs.json"

def predict_single_transaction(raw_data, model_path="models/best_model.pkl", scaler_path="models/scaler.pkl", log=True):
    """
    Predicts whether a single transaction is fraudulent.
    
    Inputs:
        raw_data (dict): Dictionary with V1-V28, Time, Amount.
        model_path (str): Path to the saved model file.
        scaler_path (str): Path to the saved RobustScaler file.
        log (bool): If True, logs this prediction to data/prediction_logs.json.
        
    Returns:
        dict: Predictions results including probability, risk level, confidence, and SHAP explanation.
    """
    # 1. Check if model and scaler exist
    if not os.path.exists(model_path) or not os.path.exists(scaler_path):
        raise FileNotFoundError("Model or scaler file missing. Please train the model first.")
        
    model = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    
    # 2. Convert raw dictionary to DataFrame
    df = pd.DataFrame([raw_data])
    
    # Keep copy of original time and amount for display logs
    orig_time = float(raw_data.get('Time', 0.0))
    orig_amount = float(raw_data.get('Amount', 0.0))
    
    # Ensure all V1-V28 features exist
    pca_cols = [f'V{i}' for i in range(1, 29)]
    for col in pca_cols:
        if col not in df.columns:
            df[col] = 0.0
            
    if 'Time' not in df.columns:
        df['Time'] = 0.0
    if 'Amount' not in df.columns:
        df['Amount'] = 0.0
        
    # 3. Apply Feature Engineering on raw data (this adds Hour_Of_Day, Log_Amount, PCA stats)
    df_engineered = engineer_features(df)
    
    # 4. Scale Time and Amount using the fitted scaler
    # RobustScaler was fit on [['Time', 'Amount']]. We transform them in place in the engineered df
    scaled_features = scaler.transform(df_engineered[['Time', 'Amount']])
    df_engineered['Time'] = scaled_features[:, 0]
    df_engineered['Amount'] = scaled_features[:, 1]
    
    # 5. Model Inference
    # Ensure features are in the exact order the model expects
    # In train.py, the columns are: features of df except Class.
    # Let's inspect what features the model was trained on. We can get them from the background data.
    background_path = "models/shap_background.pkl"
    if os.path.exists(background_path):
        background_df = joblib.load(background_path)
        model_features = background_df.columns.tolist()
        df_model_input = df_engineered[model_features]
    else:
        # Fallback if no background file
        df_model_input = df_engineered
        
    # Get prediction and probabilities
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(df_model_input)[0, 1])
        prediction = int(model.predict(df_model_input)[0])
    elif hasattr(model, "decision_function"):
        decision = float(model.decision_function(df_model_input)[0])
        prob = float(1 / (1 + np.exp(-decision))) # Sigmoid conversion
        prediction = int(decision > 0)
    else:
        prediction = int(model.predict(df_model_input)[0])
        prob = float(prediction)
        
    # 6. Determine Risk Level and Confidence
    # Low: prob < 0.20, Medium: 0.20 - 0.70, High: >= 0.70
    if prob < 0.20:
        risk_level = "Low"
    elif prob < 0.70:
        risk_level = "Medium"
    else:
        risk_level = "High"
        
    # Confidence: how sure is the model (near 0 or near 1 is high confidence)
    confidence = float(prob if prediction == 1 else (1.0 - prob))
    
    # 7. Get SHAP Explanations
    # Convert df_engineered's first row back to dictionary for SHAP function
    engineered_dict = df_engineered.iloc[0].to_dict()
    shap_explanations = explain_transaction(engineered_dict, model_path=model_path, background_path=background_path)
    
    # 8. Log prediction to file
    result = {
        'id': datetime.datetime.now().strftime("%Y%m%d%H%M%S%f"),
        'timestamp': datetime.datetime.now().isoformat(),
        'original_time': orig_time,
        'original_amount': orig_amount,
        'probability': prob,
        'prediction': prediction,
        'risk_level': risk_level,
        'confidence': confidence,
        'explanation': shap_explanations[:8]  # Only store top 8 contributors to save log space
    }
    
    if log:
        log_prediction(result)
        
    return result

def log_prediction(prediction_record):
    """Saves a prediction record to prediction_logs.json file."""
    os.makedirs(os.path.dirname(LOG_FILE_PATH), exist_ok=True)
    
    logs = []
    if os.path.exists(LOG_FILE_PATH):
        try:
            with open(LOG_FILE_PATH, 'r') as f:
                logs = json.load(f)
        except Exception:
            logs = []
            
    # Append at start to keep chronological order (newest first)
    logs.insert(0, prediction_record)
    
    # Limit logs size to 100 entries to prevent files from growing excessively large
    logs = logs[:100]
    
    try:
        with open(LOG_FILE_PATH, 'w') as f:
            json.dump(logs, f, indent=4)
    except Exception as e:
        print(f"Error writing to prediction log file: {e}")

if __name__ == "__main__":
    # Test script
    test_data = {f'V{i}': 0.05 for i in range(1, 29)}
    test_data['Time'] = 100.0
    test_data['Amount'] = 45.5
    
    print("Testing inference engine...")
    try:
        res = predict_single_transaction(test_data, log=False)
        print("Inference completed successfully:")
        print(f"Probability: {res['probability']:.4f}, Risk: {res['risk_level']}, Confidence: {res['confidence']:.4f}")
    except Exception as e:
        print(f"Prediction failed (probably model not trained yet): {e}")
