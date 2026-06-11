# Credit Card Fraud Detection System 🛡️

A production-grade, end-to-end Machine Learning system to detect fraudulent credit card transactions in real-time. The system implements advanced data preprocessing, handles extreme class imbalance, trains and tunes multiple classifiers, generates explainable AI diagnostics (SHAP), and provides a premium interactive cyber-security web dashboard.

---

## 📌 Problem Statement

Credit card fraud represents billions of dollars in losses annually. Detecting fraud is particularly challenging because:
1. **Extreme Class Imbalance**: Fraudulent transactions account for less than 0.2% of all records.
2. **Dynamic Patterns**: Fraud behaviors shift constantly, necessitating models that generalize effectively.
3. **Operational Precision**: The system must maximize detection rate (**Recall**) to block fraud, while minimizing false alarms (**Precision**) to prevent customer friction.

This system delivers a robust, explainable, and scalable model optimized specifically to balance these competing requirements.

---

## 📊 Dataset Information

The system utilizes the standard credit card transaction dataset containing transactions made by European cardholders in September 2013.
* **Total Transactions**: 284,807
* **Legitimate Cases**: 284,315 (99.83%)
* **Fraudulent Cases**: 492 (0.17%)
* **Features**:
  * `Time`: Seconds elapsed between each transaction and the first transaction in the dataset.
  * `Amount`: The transaction monetary value.
  * `V1 - V28`: PCA-transformed numeric components (used to protect cardholder privacy).
  * `Class`: Target variable (1 for Fraud, 0 for Legitimate).

---

## 🛠️ Methodology & Machine Learning Pipeline

```mermaid
graph TD
    A[Raw Dataset] --> B[Data Preprocessing]
    B -->|Remove Duplicates & Impute| C[Feature Engineering]
    C -->|Extract Hour & Log Amount| D[Feature Scaling]
    D -->|RobustScaler| E[Outlier Cleaning]
    E -->|Isolation Forest| F[Imbalance Handling]
    F -->|SMOTE / Oversampling| G[Model Exploration & Tuning]
    G -->|Grid Search & Cross-Validation| H[Model Evaluation & Selection]
    H -->|Save Best Model| I[SHAP Explanations & Inference]
```

### 1. Data Preprocessing & Cleaning
* **Duplicate Removal**: Removes duplicate transactions to prevent data leakage.
* **Missing Value Handling**: Handles missing records using median/mode imputation dynamically.
* **Robust Scaling**: Fits `RobustScaler` on `Time` and `Amount` to handle massive transaction amount outliers safely.
* **Outlier Filtering**: Fits an `Isolation Forest` with 1% contamination. Outliers are filtered *only* from the legitimate class (Class 0) to avoid deleting critical fraud examples.

### 2. Feature Engineering
* **Temporal Patterns**: Extracts `Hour_Of_Day` from `Time` to capture diurnal fraud habits.
* **Log Transforms**: Applies `log1p` to `Amount` to normalize highly skewed amount scales.
* **PCA Statistics**: Computes row-wise mean, standard deviation, and absolute sum across the V1-V28 vectors to capture structural anomaly variances.

### 3. Imbalance Mitigation
Supports multiple balancing techniques:
* **SMOTE** (Synthetic Minority Over-sampling Technique)
* **Random Oversampling**
* **Random Undersampling**
* **Class Weights** (using classifier-level weight adjustments)

### 4. Hyperparameter Search
Tuned 7 classifiers using `RandomizedSearchCV` across a 3-fold stratified cross-validation split:
1. **Logistic Regression**
2. **Random Forest**
3. **XGBoost**
4. **LightGBM**
5. **CatBoost**
6. **Support Vector Machine (Linear SVM)**
7. **Multi-Layer Perceptron (MLP)**

---

## 📈 Model Performance

The following comparisons were recorded on the hold-out test set (20% split) during pipeline execution:

| Model | Precision | Recall | F1-Score | PR-AUC |
| :--- | :---: | :---: | :---: | :---: |
| **Random Forest** | **0.9620** | **0.8000** | **0.8736** | **0.8448** |
| **XGBoost** | 0.2316 | 0.8632 | 0.3653 | 0.8289 |
| **LightGBM** | 0.6417 | 0.8105 | 0.7163 | 0.7512 |
| **CatBoost** | 0.1882 | 0.8421 | 0.3077 | 0.8162 |
| **Support Vector Machine** | 0.0730 | 0.8842 | 0.1349 | 0.8304 |
| **Multi-Layer Perceptron** | 0.5000 | 0.8211 | 0.6215 | 0.8178 |
| **Logistic Regression** | 0.0611 | 0.8947 | 0.1143 | 0.8241 |

*Note: Models are optimized to maximize the **Precision-Recall Area Under Curve (PR-AUC)** rather than standard ROC-AUC, as PR-AUC is the most reliable metric for highly skewed classification targets.*

---

## 🖥️ System Architecture & Web Application

The system is organized into a clean, production-ready directory structure:

```
CreditCardFraudDetection/
│
├── data/                       # Dataset directories and query logs
│   ├── creditcard.csv          # Raw data file
│   └── prediction_logs.json    # Transaction audit history
│
├── notebooks/                  # Model design and prototyping drafts
│
├── models/                     # Saved binary artifacts
│   ├── best_model.pkl          # Selected classifier binary
│   ├── scaler.pkl              # Fitted RobustScaler
│   ├── model_comparison.json   # Model validation metrics
│   └── shap_background.pkl     # SHAP background explainer sample
│
├── static/                     # Web app stylesheet and charts
│   ├── style.css               # Main cybersecurity stylesheet
│   ├── confusion_matrix.png    # Matplotlib confusion matrix plot
│   ├── roc_curve.png           # Matplotlib ROC curve
│   ├── pr_curve.png            # Matplotlib Precision-Recall curve
│   └── feature_importance.png  # Top variables importance plot
│
├── templates/                  # Frontend markup views
│   └── index.html              # Interactive user interface template
│
├── src/                        # Core codebase modules
│   ├── preprocessing.py        # Cleaning, scaling, and outlier removal
│   ├── feature_engineering.py  # Feature extraction and transformation
│   ├── train.py                # Hyperparameter tuning and model training
│   ├── evaluate.py             # Performance evaluation and plotting
│   ├── predict.py              # Production inference entrypoint
│   └── explain.py              # SHAP Shapley value explanation generator
│
├── app.py                      # Flask web application and APIs
├── requirements.txt            # Package dependencies manifest
└── fraud_model.pkl             # Best model duplicated to root
```

---

## 🚀 Deployment Instructions

### 1. Prerequisites
Ensure you have Python 3.12+ (tested on Python 3.14.0) and pip installed.

### 2. Clone and Setup Environment
Navigate to the directory and install dependencies:
```bash
pip install -r requirements.txt
```

### 3. Run the ML Pipeline (Optional)
If you want to re-run the entire pipeline, search parameters, evaluate models, and save artifacts:
```bash
python -m src.train
```

### 4. Launch the Web Application
Start the Flask local development server:
```bash
python app.py
```
Open your web browser and navigate to:
```
http://localhost:5000
```

---

## 🔮 Future Scope

1. **Incremental Learning**: Integrate streaming data training using River or online gradient estimators.
2. **Deep Learning Architectures**: Introduce Autoencoders and TabNet to model anomalous sequences.
3. **API Rate Limiting & Auth**: Add token authentication (JWT) and rate limiting for commercial usage.
4. **Cloud Deployment**: Package the Flask app inside a Docker container for AWS ECS / GCP Cloud Run deployment.
