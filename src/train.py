import os
import joblib
import json
import shutil
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, RandomizedSearchCV
from sklearn.metrics import classification_report, precision_recall_curve, auc, f1_score, recall_score, precision_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import LinearSVC
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

from imblearn.over_sampling import SMOTE, RandomOverSampler
from imblearn.under_sampling import RandomUnderSampler

from src.preprocessing import preprocess_pipeline
from src.evaluate import evaluate_models  # Will be implemented next

def split_dataset(df, target_col='Class', test_size=0.2, random_state=42):
    """Splits dataframe into stratified train and test sets."""
    print("Splitting dataset into train and test sets...")
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    print(f"Train set shape: {X_train.shape}, Test set shape: {X_test.shape}")
    print(f"Train class distribution:\n{y_train.value_counts(normalize=True)}")
    return X_train, X_test, y_train, y_test

def handle_imbalance(X_train, y_train, method='smote', random_state=42):
    """
    Addresses class imbalance in the training set.
    Methods: 'smote', 'oversample', 'undersample', 'weights', 'none'
    """
    print(f"Addressing class imbalance using method: {method}...")
    if method == 'smote':
        smote = SMOTE(random_state=random_state, k_neighbors=5)
        X_res, y_res = smote.fit_resample(X_train, y_train)
    elif method == 'oversample':
        ros = RandomOverSampler(random_state=random_state)
        X_res, y_res = ros.fit_resample(X_train, y_train)
    elif method == 'undersample':
        rus = RandomUnderSampler(random_state=random_state)
        X_res, y_res = rus.fit_resample(X_train, y_train)
    elif method in ['weights', 'none']:
        # Handled at model level or left as-is
        X_res, y_res = X_train.copy(), y_train.copy()
    else:
        raise ValueError(f"Unknown imbalance handling method: {method}")
    
    print(f"Resampled train set shape: {X_res.shape}, positive class count: {sum(y_res)}")
    return X_res, y_res

def train_and_tune_models(X_train, y_train, X_test, y_test, imbalance_method='smote', random_state=42):
    """
    Trains 7 machine learning models, tunes hyperparameters using RandomizedSearchCV,
    and returns a dictionary of the best tuned models.
    """
    # Define models
    models_dict = {}
    
    # 1. Logistic Regression
    lr_params = {
        'C': [0.01, 0.1, 1.0, 10.0],
        'penalty': ['l2']
    }
    lr_cls = LogisticRegression(
        max_iter=1000, 
        class_weight='balanced' if imbalance_method == 'weights' else None,
        random_state=random_state
    )
    models_dict['Logistic Regression'] = (lr_cls, lr_params)
    
    # 2. Random Forest
    rf_params = {
        'n_estimators': [50, 100],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5]
    }
    rf_cls = RandomForestClassifier(
        class_weight='balanced' if imbalance_method == 'weights' else None,
        random_state=random_state,
        n_jobs=-1
    )
    models_dict['Random Forest'] = (rf_cls, rf_params)
    
    # 3. XGBoost
    # Calculate scale_pos_weight for weights method
    neg_count = sum(y_train == 0)
    pos_count = sum(y_train == 1)
    scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
    
    xgb_params = {
        'n_estimators': [50, 100],
        'max_depth': [3, 6, 9],
        'learning_rate': [0.01, 0.1, 0.2]
    }
    xgb_cls = XGBClassifier(
        scale_pos_weight=scale_pos_weight if imbalance_method == 'weights' else 1,
        random_state=random_state,
        eval_metric='logloss',
        n_jobs=-1
    )
    models_dict['XGBoost'] = (xgb_cls, xgb_params)
    
    # 4. LightGBM
    lgb_params = {
        'n_estimators': [50, 100],
        'max_depth': [5, 10, -1],
        'learning_rate': [0.01, 0.1, 0.2],
        'num_leaves': [15, 31, 63]
    }
    lgb_cls = LGBMClassifier(
        class_weight='balanced' if imbalance_method == 'weights' else None,
        random_state=random_state,
        verbosity=-1,
        n_jobs=-1
    )
    models_dict['LightGBM'] = (lgb_cls, lgb_params)
    
    # 5. CatBoost
    cat_params = {
        'iterations': [50, 100],
        'depth': [4, 6, 8],
        'learning_rate': [0.01, 0.1]
    }
    cat_cls = CatBoostClassifier(
        auto_class_weights='Balanced' if imbalance_method == 'weights' else None,
        random_state=random_state,
        verbose=0
    )
    models_dict['CatBoost'] = (cat_cls, cat_params)
    
    # 6. Support Vector Machine
    # To prevent O(N^3) complexity stalling on full dataset, we use LinearSVC
    svm_params = {
        'C': [0.01, 0.1, 1.0, 10.0]
    }
    svm_cls = LinearSVC(
        class_weight='balanced' if imbalance_method == 'weights' else None,
        dual=False,
        max_iter=2000,
        random_state=random_state
    )
    models_dict['Support Vector Machine'] = (svm_cls, svm_params)
    
    # 7. Multi-Layer Perceptron (Neural Network)
    mlp_params = {
        'alpha': [0.0001, 0.001, 0.01],
        'hidden_layer_sizes': [(64, 32), (100,)]
    }
    mlp_cls = MLPClassifier(
        max_iter=50, # Keep iterations small for performance
        random_state=random_state
    )
    models_dict['Multi-Layer Perceptron'] = (mlp_cls, mlp_params)
    
    trained_models = {}
    
    # Execute resampling for the training inputs
    X_train_res, y_train_res = handle_imbalance(X_train, y_train, method=imbalance_method, random_state=random_state)
    
    for name, (model, params) in models_dict.items():
        print(f"\n--- Tuning and training {name} ---")
        
        # Optimize using RandomizedSearchCV
        # Use F1-score or PR-AUC (f1 score is a good general estimator for search)
        search = RandomizedSearchCV(
            model, 
            param_distributions=params, 
            n_iter=4, # Search 4 random parameter combinations
            cv=3, 
            scoring='f1', 
            random_state=random_state, 
            n_jobs=-1
        )
        
        # Safe training for models that take too long
        if name == 'Support Vector Machine' and X_train_res.shape[0] > 50000:
            # If dataset is extremely large, train SVM on a balanced/smaller stratified sample
            print("dataset is very large for SVM training. Sampling representative training split...")
            # Sample all positive class cases, plus a 10x sample of negative class cases
            pos_indices = y_train_res[y_train_res == 1].index
            neg_indices = y_train_res[y_train_res == 0].index
            sampled_neg_indices = np.random.choice(neg_indices, size=min(len(neg_indices), len(pos_indices) * 10), replace=False)
            svm_sample_indices = np.concatenate([pos_indices, sampled_neg_indices])
            X_svm = X_train_res.loc[svm_sample_indices]
            y_svm = y_train_res.loc[svm_sample_indices]
            search.fit(X_svm, y_svm)
        elif name == 'Multi-Layer Perceptron' and X_train_res.shape[0] > 100000:
            # Downsample MLP training if dataset is too massive
            print("dataset is large for MLP training. Sampling representative training split...")
            pos_indices = y_train_res[y_train_res == 1].index
            neg_indices = y_train_res[y_train_res == 0].index
            sampled_neg_indices = np.random.choice(neg_indices, size=min(len(neg_indices), 50000), replace=False)
            mlp_sample_indices = np.concatenate([pos_indices, sampled_neg_indices])
            X_mlp = X_train_res.loc[mlp_sample_indices]
            y_mlp = y_train_res.loc[mlp_sample_indices]
            search.fit(X_mlp, y_mlp)
        else:
            search.fit(X_train_res, y_train_res)
            
        best_model = search.best_estimator_
        print(f"Best parameters for {name}: {search.best_params_}")
        print(f"Best cross-validation F1-Score: {search.best_score_:.4f}")
        
        trained_models[name] = best_model
        
    return trained_models

def select_and_save_best_model(trained_models, X_test, y_test, models_dir="models"):
    """
    Evaluates all trained models on the hold-out test set,
    compares them, selects the best, and saves it.
    """
    print("\n--- Evaluating Models and Selecting Best Performer ---")
    best_model_name = None
    best_f1 = -1
    best_model = None
    
    comparison_metrics = {}
    
    for name, model in trained_models.items():
        y_pred = model.predict(X_test)
        
        # Handle decision functions vs probability predict
        if hasattr(model, "predict_proba"):
            y_prob = model.predict_proba(X_test)[:, 1]
        elif hasattr(model, "decision_function"):
            y_prob = model.decision_function(X_test)
            # normalize decision function to [0,1] range as a pseudo-probability
            y_prob = 1 / (1 + np.exp(-y_prob))
        else:
            y_prob = y_pred.astype(float)
            
        f1 = f1_score(y_test, y_pred)
        recall = recall_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred)
        
        # Calculate PR-AUC
        p_curve, r_curve, _ = precision_recall_curve(y_test, y_prob)
        pr_auc = auc(r_curve, p_curve)
        
        comparison_metrics[name] = {
            'Precision': float(precision),
            'Recall': float(recall),
            'F1-Score': float(f1),
            'PR-AUC': float(pr_auc)
        }
        
        print(f"{name}: Precision = {precision:.4f}, Recall = {recall:.4f}, F1-Score = {f1:.4f}, PR-AUC = {pr_auc:.4f}")
        
        # Selection criteria: optimize for PR-AUC / F1-Score
        if pr_auc > best_f1:
            best_f1 = pr_auc
            best_model_name = name
            best_model = model
            
    print(f"\nWinner: {best_model_name} with PR-AUC = {best_f1:.4f}")
    
    # Save the best model
    os.makedirs(models_dir, exist_ok=True)
    best_model_path = os.path.join(models_dir, 'best_model.pkl')
    joblib.dump(best_model, best_model_path)
    print(f"Saved best model to {best_model_path}")
    
    # Copy to root as fraud_model.pkl as requested
    shutil.copy(best_model_path, 'fraud_model.pkl')
    print("Copied best model to project root as 'fraud_model.pkl'")
    
    # Save the model comparison dictionary for dashboard
    comparison_path = os.path.join(models_dir, 'model_comparison.json')
    with open(comparison_path, 'w') as f:
        json.dump(comparison_metrics, f, indent=4)
        
    return best_model_name, best_model

def run_pipeline(data_path="data/creditcard.csv", imbalance_method='smote'):
    # Preprocess
    df = preprocess_pipeline(data_path)
    
    # Split
    X_train, X_test, y_train, y_test = split_dataset(df)
    
    # Save test set variables for evaluation script
    os.makedirs("models", exist_ok=True)
    joblib.dump((X_test, y_test), "models/test_set.pkl")
    # Save a small subset of train features for fitting the SHAP explainer
    # We use a summary set of X_train (e.g. 200 samples) to make SHAP calculations fast
    joblib.dump(X_train.sample(200, random_state=42), "models/shap_background.pkl")
    
    # Train
    trained_models = train_and_tune_models(X_train, y_train, X_test, y_test, imbalance_method=imbalance_method)
    
    # Select & Save
    best_name, best_model = select_and_save_best_model(trained_models, X_test, y_test)
    
    # Run evaluation script (which creates the detailed metric plots)
    evaluate_models("models/test_set.pkl", "models/model_comparison.json")
    
    print("\n--- Pipeline Completed Successfully ---")

if __name__ == "__main__":
    run_pipeline()
