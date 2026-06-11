import os
import json
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Non-interactive backend for server/script usage
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, roc_curve, precision_recall_curve, auc, classification_report

def evaluate_models(test_set_path="models/test_set.pkl", comparison_path="models/model_comparison.json"):
    """
    Loads test set, evaluates the saved best model, generates evaluation plots,
    and stores output figures inside the Flask static/ directory.
    """
    print("\n--- Running Pipeline Evaluation and Generating Visualizations ---")
    
    # Check inputs
    if not os.path.exists(test_set_path):
        print(f"Test set not found at {test_set_path}. Skipping evaluation script.")
        return
        
    X_test, y_test = joblib.load(test_set_path)
    
    best_model_path = "models/best_model.pkl"
    if not os.path.exists(best_model_path):
        print(f"Best model not found at {best_model_path}. Skipping evaluation script.")
        return
        
    model = joblib.load(best_model_path)
    
    # 1. Generate predictions
    y_pred = model.predict(X_test)
    if hasattr(model, "predict_proba"):
        y_prob = model.predict_proba(X_test)[:, 1]
    elif hasattr(model, "decision_function"):
        y_prob = model.decision_function(X_test)
        y_prob = 1 / (1 + np.exp(-y_prob)) # Pseudo-probability
    else:
        y_prob = y_pred.astype(float)
        
    # Create static directory if it doesn't exist
    static_dir = "static"
    os.makedirs(static_dir, exist_ok=True)
    
    # 2. Confusion Matrix Plot
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y_test, y_pred)
    # Define aesthetic cyan/blue colors for dark/light themes
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Legitimate', 'Fraudulent'],
                yticklabels=['Legitimate', 'Fraudulent'])
    plt.ylabel('Actual Label')
    plt.xlabel('Predicted Label')
    plt.title('Confusion Matrix - Best Model')
    plt.tight_layout()
    cm_path = os.path.join(static_dir, 'confusion_matrix.png')
    plt.savefig(cm_path, dpi=150)
    plt.close()
    print(f"Saved confusion matrix plot to {cm_path}")
    
    # 3. ROC Curve Plot
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(6, 5))
    plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('Receiver Operating Characteristic (ROC)')
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(static_dir, 'roc_curve.png')
    plt.savefig(roc_path, dpi=150)
    plt.close()
    print(f"Saved ROC curve plot to {roc_path}")
    
    # 4. Precision-Recall Curve Plot
    precision, recall, _ = precision_recall_curve(y_test, y_prob)
    pr_auc = auc(recall, precision)
    
    plt.figure(figsize=(6, 5))
    plt.plot(recall, precision, color='blue', lw=2, label=f'PR curve (AUC = {pr_auc:.4f})')
    plt.xlabel('Recall')
    plt.ylabel('Precision')
    plt.ylim([0.0, 1.05])
    plt.xlim([0.0, 1.0])
    plt.title('Precision-Recall Curve')
    plt.legend(loc="lower left")
    plt.tight_layout()
    pr_path = os.path.join(static_dir, 'pr_curve.png')
    plt.savefig(pr_path, dpi=150)
    plt.close()
    print(f"Saved PR curve plot to {pr_path}")
    
    # 5. Feature Importance Plot
    # Check if model has feature importances
    has_importance = False
    importances = None
    feature_names = X_test.columns.tolist()
    
    if hasattr(model, "feature_importances_"):
        importances = model.feature_importances_
        has_importance = True
    elif hasattr(model, "coef_"):
        importances = np.abs(model.coef_[0])
        has_importance = True
        
    if has_importance and importances is not None:
        plt.figure(figsize=(8, 6))
        indices = np.argsort(importances)[::-1]
        
        # Plot top 15 features
        top_k = min(15, len(feature_names))
        top_indices = indices[:top_k]
        
        sns.barplot(
            x=[importances[i] for i in top_indices],
            y=[feature_names[i] for i in top_indices],
            palette='viridis',
            hue=[feature_names[i] for i in top_indices],
            legend=False
        )
        
        plt.title('Top Feature Importances / Coefficients')
        plt.xlabel('Relative Importance')
        plt.ylabel('Feature Name')
        plt.tight_layout()
        importance_path = os.path.join(static_dir, 'feature_importance.png')
        plt.savefig(importance_path, dpi=150)
        plt.close()
        print(f"Saved feature importance plot to {importance_path}")
    else:
        print("Model does not support feature importance/coefficients plotting. Skipping.")
        
    # Write text evaluation summary
    report = classification_report(y_test, y_pred, output_dict=True)
    summary_path = os.path.join(static_dir, 'classification_report.json')
    with open(summary_path, 'w') as f:
        json.dump(report, f, indent=4)
    print(f"Saved classification report JSON to {summary_path}")

if __name__ == "__main__":
    evaluate_models()
