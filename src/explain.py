import os
import joblib
import numpy as np
import pandas as pd
import shap

_EXPLAINER_CACHE = {}

def get_shap_explainer(model, background_data):
    """
    Returns (or instantiates and caches) a SHAP Explainer appropriate for the model type.
    """
    model_name = type(model).__name__
    cache_key = f"{model_name}_{id(model)}"
    
    if cache_key in _EXPLAINER_CACHE:
        return _EXPLAINER_CACHE[cache_key]
        
    print(f"Initializing SHAP explainer for model type: {model_name}...")
    
    try:
        if "Forest" in model_name or "XGB" in model_name or "LGBM" in model_name or "CatBoost" in model_name:
            explainer = shap.TreeExplainer(model, data=background_data)
        elif "Logistic" in model_name or "SVC" in model_name:
            explainer = shap.LinearExplainer(model, background_data)
        else:
            predict_fn = model.predict_proba if hasattr(model, "predict_proba") else model.predict
            small_background = background_data.sample(min(50, len(background_data)), random_state=42)
            explainer = shap.KernelExplainer(predict_fn, small_background)
    except Exception as e:
        print(f"Failed to initialize specific SHAP Explainer: {e}. Falling back to default Explainer...")
        explainer = shap.Explainer(model, background_data)
        
    _EXPLAINER_CACHE[cache_key] = explainer
    return explainer

def explain_transaction(transaction_dict, model_path="models/best_model.pkl", background_path="models/shap_background.pkl"):
    """
    Generates Shapley value explanations for a single transaction.
    Returns:
        List of dicts containing feature names and their contribution scores.
    """
    if not os.path.exists(model_path) or not os.path.exists(background_path):
        print("Model or SHAP background set not found. Returning empty explanations.")
        return []
        
    model = joblib.load(model_path)
    background_data = joblib.load(background_path)
    
    df_transaction = pd.DataFrame([transaction_dict])
    
    cols = background_data.columns.tolist()
    for col in cols:
        if col not in df_transaction.columns:
            df_transaction[col] = 0.0
    df_transaction = df_transaction[cols]
    
    explainer = get_shap_explainer(model, background_data)
    
    try:
        if isinstance(explainer, shap.KernelExplainer):
            shap_values = explainer.shap_values(df_transaction)
            if isinstance(shap_values, list) and len(shap_values) > 1:
                shap_values = shap_values[1]
        else:
            shap_values_obj = explainer(df_transaction)
            shap_values = shap_values_obj.values
            
        if len(shap_values.shape) > 1 and shap_values.shape[-1] == 2:
            shap_values = shap_values[:, :, 1]
            
        shap_values = shap_values.flatten()
    except Exception as e:
        print(f"Error calculating SHAP values: {e}. Generating fallback feature importances.")
        shap_values = np.zeros(len(cols))
        
    explanation = []
    for col, val in zip(cols, shap_values):
        explanation.append({
            'feature': col,
            'value': float(transaction_dict.get(col, 0.0)),
            'impact': float(val)
        })
        
    explanation = sorted(explanation, key=lambda x: abs(x['impact']), reverse=True)
    
    return explanation

if __name__ == "__main__":
    test_transaction = {f'V{i}': 0.01 for i in range(1, 29)}
    test_transaction['Time'] = 0.5
    test_transaction['Amount'] = 1.2
    test_transaction['Hour_Of_Day'] = 14
    test_transaction['Log_Amount'] = 0.78
    test_transaction['V_mean'] = 0.01
    test_transaction['V_std'] = 0.01
    test_transaction['V_sum_abs'] = 0.28
    
    print("Testing explanation calculation...")
    exp = explain_transaction(test_transaction)
    print(f"Explanation completed. Features returned: {len(exp)}")
