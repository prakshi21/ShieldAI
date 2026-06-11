import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
import joblib

def load_data(file_path):
    """Loads the credit card transactions dataset."""
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Dataset not found at {file_path}")
    print(f"Loading dataset from {file_path}...")
    df = pd.read_csv(file_path)
    print(f"Loaded {df.shape[0]} rows and {df.shape[1]} columns.")
    return df

def handle_missing_values(df):
    """Checks for and handles missing values in the dataset."""
    missing_count = df.isnull().sum().sum()
    if missing_count > 0:
        print(f"Found {missing_count} missing values. Performing imputation...")
        # Fill numeric missing values with median
        for col in df.select_dtypes(include=[np.number]).columns:
            df[col] = df[col].fillna(df[col].median())
        # Fill categorical missing values with mode
        for col in df.select_dtypes(include=['object', 'category']).columns:
            df[col] = df[col].fillna(df[col].mode()[0])
    else:
        print("No missing values detected.")
    return df

def remove_duplicates(df):
    """Removes duplicate rows from the dataset."""
    duplicate_count = df.duplicated().sum()
    if duplicate_count > 0:
        print(f"Found {duplicate_count} duplicate rows. Removing duplicates...")
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"New shape after duplicate removal: {df.shape}")
    else:
        print("No duplicate rows found.")
    return df

def scale_features(df, scaler_dir="models", fit=True):
    """Scales the 'Amount' and 'Time' columns using RobustScaler."""
    os.makedirs(scaler_dir, exist_ok=True)
    scaler_path = os.path.join(scaler_dir, 'scaler.pkl')
    
    # Initialize scaler
    if fit:
        scaler = RobustScaler()
        print("Fitting RobustScaler on Time and Amount features...")
        df[['Time', 'Amount']] = scaler.fit_transform(df[['Time', 'Amount']])
        # Save the scaler for inference
        joblib.dump(scaler, scaler_path)
        print(f"Scaler saved to {scaler_path}")
    else:
        if not os.path.exists(scaler_path):
            raise FileNotFoundError(f"Scaler not found at {scaler_path} for inference scaling.")
        scaler = joblib.load(scaler_path)
        df[['Time', 'Amount']] = scaler.transform(df[['Time', 'Amount']])
        
    return df, scaler

def detect_outliers_isolation_forest(df, contamination=0.01, remove_from_fraud=False):
    """
    Detects outliers using Isolation Forest.
    To prevent deleting actual fraud cases, we can choose to only remove outliers
    from the legitimate class (Class = 0).
    """
    print("Running outlier detection using Isolation Forest...")
    # Features used for outlier detection
    features = [col for col in df.columns if col not in ['Class']]
    
    iso = IsolationForest(contamination=contamination, random_state=42, n_jobs=-1)
    outlier_preds = iso.fit_predict(df[features])
    
    # -1 indicates outlier, 1 indicates normal
    outliers = outlier_preds == -1
    outlier_indices = df[outliers].index
    
    print(f"Identified {len(outlier_indices)} potential outliers out of {df.shape[0]} samples.")
    
    if len(outlier_indices) > 0:
        if not remove_from_fraud and 'Class' in df.columns:
            # Only remove outliers if they belong to Class 0 (non-fraud)
            legit_outliers = df[(df.index.isin(outlier_indices)) & (df['Class'] == 0)].index
            fraud_outliers = df[(df.index.isin(outlier_indices)) & (df['Class'] == 1)].index
            print(f"Outliers distribution: Legitimate class: {len(legit_outliers)}, Fraudulent class: {len(fraud_outliers)}")
            print(f"Removing {len(legit_outliers)} outliers from the legitimate class only.")
            df = df.drop(legit_outliers).reset_index(drop=True)
        else:
            print(f"Removing all {len(outlier_indices)} outliers from the dataset.")
            df = df.drop(outlier_indices).reset_index(drop=True)
            
    print(f"Final shape after outlier handling: {df.shape}")
    return df

def preprocess_pipeline(file_path, scaler_dir="models", clean_outliers=True):
    """Full preprocessing pipeline for training."""
    from src.feature_engineering import engineer_features
    df = load_data(file_path)
    df = handle_missing_values(df)
    df = remove_duplicates(df)
    
    # Categorical encoding (Not needed for creditcard.csv but added for robustness)
    # If there are object or category columns, label encode or one-hot encode them
    for col in df.select_dtypes(include=['object', 'category']).columns:
        if col != 'Class':
            print(f"Encoding categorical column: {col}")
            df = pd.get_dummies(df, columns=[col], drop_first=True)
            
    # Apply feature engineering on raw data
    df = engineer_features(df)
    
    df, scaler = scale_features(df, scaler_dir=scaler_dir, fit=True)
    
    if clean_outliers:
        df = detect_outliers_isolation_forest(df, contamination=0.01, remove_from_fraud=False)
        
    return df

if __name__ == "__main__":
    # Test run
    df = preprocess_pipeline("data/creditcard.csv")
    print("Preprocessing test completed successfully.")
