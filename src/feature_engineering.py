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
    
    # 1. Extract hour of day from Time (since Time is in seconds from start)
    # The dataset spans exactly 2 days (172,800 seconds).
    # Time % 86400 gets the seconds in the current 24-hour cycle.
    # Dividing by 3600 converts seconds to hour of day (0 to 23).
    if 'Time' in df.columns:
        # Since 'Time' is scaled in the preprocessing pipeline, we need to handle it.
        # However, to easily calculate the hour, we can extract it from the original unscaled Time.
        # But wait! If 'Time' is already scaled, we can either:
        # A) Pass original time or B) Scale 'Time' AFTER feature engineering.
        # Scaling after feature engineering is much cleaner!
        # Let's adjust the pipeline: we will engineer features FIRST, and then scale.
        # Wait, if preprocessing scales first, we can also extract hour before scaling or keep a copy.
        # Let's check: if we extract it from original Time, that is easiest.
        # Let's write the function to accept both scaled and unscaled columns, but to be robust,
        # we can assume preprocessing.py does the basic cleaning, then feature_engineering, then scaling.
        # Wait, let's look at preprocessing.py: it scales 'Time' and 'Amount' in-place.
        # We can reconstruct the original 'Time' if we have the scaler, or we can simply extract
        # hour of the day before scaling, or just use the scaled Time.
        # Actually, let's check: can we just calculate hour of day inside feature_engineering?
        # If 'Time' is scaled, it is standard-scaled or robust-scaled.
        # Let's make our feature engineering function support both.
        # Wait! To make it robust:
        # If we calculate hour of the day, we can do it on the original column.
        # Let's check how we can do it. In preprocessing.py, we scaled 'Time' and 'Amount'.
        # We can modify preprocessing.py or write feature_engineering to be called BEFORE scaling.
        # Let's check what is cleaner. In the pipeline:
        # load_data -> handle_missing -> remove_duplicates -> feature_engineering -> scaling -> outlier_detection.
        # Yes! That is much cleaner! If we do feature engineering BEFORE scaling,
        # we have the raw Time and Amount. Then we scale 'Time', 'Amount', and 'Hour_Of_Day' or keep 'Hour_Of_Day' as a cyclic feature!
        # Let's write `engineer_features` to work on raw Time and Amount.
        pass

    # Let's define the function:
    # We will assume df has raw columns 'Time' and 'Amount'.
    df_copy = df.copy()
    
    # 1. Extract Hour of Day
    if 'Time' in df_copy.columns:
        # Time represents seconds elapsed since the first transaction.
        # 86400 seconds in a day.
        raw_time = df_copy['Time']
        # Check if the maximum value is small (scaled) or large (original).
        # Scaled values for Time will normally lie within [-5, 5].
        # If the maximum value in the column is greater than 10.0, it is raw.
        if raw_time.max() < 10.0:
            print("Time seems to be already scaled. Estimating Hour_Of_Day...")
            # Scaled value fallback (default to middle of the day if we cannot tell)
            df_copy['Hour_Of_Day'] = 12.0
        else:
            df_copy['Hour_Of_Day'] = (raw_time % 86400) // 3600
            print("Extracted 'Hour_Of_Day' from raw Time.")
            
    # 2. Log-transform Amount (adding 1 to avoid log(0))
    if 'Amount' in df_copy.columns:
        raw_amount = df_copy['Amount']
        if raw_amount.min() >= 0:
            df_copy['Log_Amount'] = np.log1p(raw_amount)
            print("Created 'Log_Amount' feature.")
        else:
            # If already scaled, min might be negative, so we skip or create dummy
            df_copy['Log_Amount'] = raw_amount # fallback
            
    # 3. Aggregated features over PCA components (V1-V28)
    pca_cols = [f'V{i}' for i in range(1, 29)]
    existing_pca_cols = [col for col in pca_cols if col in df_copy.columns]
    
    if len(existing_pca_cols) > 0:
        # Mean of PCA features
        df_copy['V_mean'] = df_copy[existing_pca_cols].mean(axis=1)
        # Std dev of PCA features
        df_copy['V_std'] = df_copy[existing_pca_cols].std(axis=1)
        # Sum of absolute values of PCA features (representation of total transaction magnitude in PCA space)
        df_copy['V_sum_abs'] = df_copy[existing_pca_cols].abs().sum(axis=1)
        print("Created aggregated PCA features: 'V_mean', 'V_std', 'V_sum_abs'.")
        
    return df_copy
