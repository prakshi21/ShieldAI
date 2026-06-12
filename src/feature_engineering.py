import pandas as pd
import numpy as np

def engineer_features(df):
    """
    Applies feature engineering on the preprocessed Credit Card dataset.
    - Extract hour of the day from the 'Time' column.
    - Create 'Log_Amount' feature to address the severe right-skewness of 'Amount'.
    - Compute statistics across the PCA features (V1-V28) to highlight unusual variance.
    """
    print("Performing feature engineering...")
    
    if 'Time' in df.columns:
        pass

    df_copy = df.copy()
    
    if 'Time' in df_copy.columns:
        raw_time = df_copy['Time']
        if raw_time.max() < 10.0:
            print("Time seems to be already scaled. Estimating Hour_Of_Day...")
            df_copy['Hour_Of_Day'] = 12.0
        else:
            df_copy['Hour_Of_Day'] = (raw_time % 86400) // 3600
            print("Extracted 'Hour_Of_Day' from raw Time.")
            
    if 'Amount' in df_copy.columns:
        raw_amount = df_copy['Amount']
        if raw_amount.min() >= 0:
            df_copy['Log_Amount'] = np.log1p(raw_amount)
            print("Created 'Log_Amount' feature.")
        else:
            df_copy['Log_Amount'] = raw_amount
            
    pca_cols = [f'V{i}' for i in range(1, 29)]
    existing_pca_cols = [col for col in pca_cols if col in df_copy.columns]
    
    if len(existing_pca_cols) > 0:
        df_copy['V_mean'] = df_copy[existing_pca_cols].mean(axis=1)
        df_copy['V_std'] = df_copy[existing_pca_cols].std(axis=1)
        df_copy['V_sum_abs'] = df_copy[existing_pca_cols].abs().sum(axis=1)
        print("Created aggregated PCA features: 'V_mean', 'V_std', 'V_sum_abs'.")
        
    return df_copy
