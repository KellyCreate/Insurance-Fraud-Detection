import streamlit as st
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (classification_report, confusion_matrix, roc_curve, auc, precision_recall_curve,
    average_precision_score, f1_score, accuracy_score, precision_score, recall_score, roc_auc_score)
from sklearn.calibration import calibration_curve


def display_model_performance():
    """
    
    """

    try:
        model_data = joblib.load("models/unsupervised/fraud_detection_model.pkl")
        test_data = joblib.load("models/unsupervised/test_set.pkl")

        model = model_data["model"]
        optimal_threshold = model_data["optimal_threshold"]
        X_test = test_data["X_test"]
        y_test = test_data["y_test"]

    except FileNotFoundError:
        st.error("Model or test data not found. Please train the model first.")
        return 
    
    # Generate predictions
    y_test_pred_proba = model.predict_proba(X_test)[:, 1]
    y_test_pred_default = model.predict(X_test)
    y_test_pred_optimized = (y_test_pred_proba >= optimal_threshold).astype(int)

    # Calculate metrics
    accuracy_default = accuracy_score(y_test, y_test_pred_default)
    precision_default = precision_score(y_test, y_test_pred_default)
    recall_default = recall_score(y_test, y_test_pred_default)
    f1_default = f1_score(y_test, y_test_pred_default)
    
    accuracy_optimized = accuracy_score(y_test, y_test_pred_optimized)
    precision_optimized = precision_score(y_test, y_test_pred_optimized)
    recall_optimized = recall_score(y_test, y_test_pred_optimized)
    f1_optimized = f1_score(y_test, y_test_pred_optimized)

    roc_auc = roc_auc_score(y_test, y_test_pred_proba)
    avg_precision = average_precision_score(y_test, y_test_pred_proba)


    # Display metrics
    st.subheader("Performance Metrics")

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Optimal Threshold", f"{optimal_threshold:.4f}")
        st.metric("ROC AUC", f"{roc_auc:.4f}")
        st.metric("Average Precision",  f"{avg_precision:.4f}")


    with col2:
        st.metric("F1 Score (Optimized)", f"{f1_optimized:.4f}")
        st.metric("Precision (Optimized)", f"{precision_optimized:.4f}")
        st.metric("Recall (Optimized)", f"{recall_optimized:.4f}")

    # Comparison of default vs optimized thresholds
    st.subheader("Threshold Comparison")

    comparison_data = {
        "Metric": ["Accuracy", "Precision",  "Recall",  "F1 Score"],
        "Default (0.5)": [accuracy_default, precision_default,  recall_default, f1_default],
        "Optimized": [accuracy_optimized, precision_optimized,  recall_optimized, f1_optimized]
    }

    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df)

    # Display classification reports
    st.subheader("Classification Reports")

    # Generate classification report as a dict
    report_default = classification_report(y_test, y_test_pred_default, output_dict=True)
    report_optimized = classification_report(y_test, y_test_pred_optimized, output_dict=True)

    # Convert to DataFrame
    df_default = pd.DataFrame(report_default).transpose()
    df_optimized = pd.DataFrame(report_optimized).transpose()

    col1, col2 = st.columns(2)

    with col1:
        st.write("Default Threshold (0.5)")
        st.dataframe(df_default.style.background_gradient(cmap="Blues").format("{:.2f}"))

    with col2:
        st.write("Optimized Threshold")
        st.dataframe(df_optimized.style.background_gradient(cmap="Greens").format("{:.2f}"))

    
    # Create visualizations
    st.subheader("Performance Visualizations")
    
    # Create a figure with subplots
    fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    fig.suptitle(f'Model Evaluation (Optimal Threshold: {optimal_threshold:.3f})', fontsize=16)
    
    # 1. Confusion Matrix (Optimized Threshold)
    cm = confusion_matrix(y_test, y_test_pred_optimized)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=axes[0, 0])
    axes[0, 0].set_title('Confusion Matrix (Optimized Threshold)')
    axes[0, 0].set_xlabel('Predicted')
    axes[0, 0].set_ylabel('Actual')
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y_test, y_test_pred_proba)
    roc_auc = auc(fpr, tpr)
    axes[0, 1].plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC curve (area = {roc_auc:.2f})')
    axes[0, 1].plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    axes[0, 1].set_xlim([0.0, 1.0])
    axes[0, 1].set_ylim([0.0, 1.05])
    axes[0, 1].set_xlabel('False Positive Rate')
    axes[0, 1].set_ylabel('True Positive Rate')
    axes[0, 1].set_title('Receiver Operating Characteristic')
    axes[0, 1].legend(loc="lower right")
    
    # 3. Precision-Recall Curve
    precision_curve, recall_curve, _ = precision_recall_curve(y_test, y_test_pred_proba)
    axes[0, 2].plot(recall_curve, precision_curve, color='darkgreen', lw=2, 
                    label=f'Precision-Recall curve (AP = {avg_precision:.2f})')
    axes[0, 2].set_xlim([0.0, 1.0])
    axes[0, 2].set_ylim([0.0, 1.05])
    axes[0, 2].set_xlabel('Recall')
    axes[0, 2].set_ylabel('Precision')
    axes[0, 2].set_title('Precision-Recall Curve')
    axes[0, 2].legend(loc="lower left")
    
    # 4. Threshold Analysis
    thresholds = np.linspace(0.01, 0.99, 100)
    precisions = []
    recalls = []
    f1_scores = []
    
    for threshold in thresholds:
        y_pred = (y_test_pred_proba >= threshold).astype(int)
        precisions.append(precision_score(y_test, y_pred, zero_division=0))
        recalls.append(recall_score(y_test, y_pred))
        f1_scores.append(f1_score(y_test, y_pred))
    
    axes[1, 0].plot(thresholds, precisions, label='Precision')
    axes[1, 0].plot(thresholds, recalls, label='Recall')
    axes[1, 0].plot(thresholds, f1_scores, label='F1')
    axes[1, 0].axvline(x=optimal_threshold, color='r', linestyle='--', label=f'Optimal Threshold ({optimal_threshold:.3f})')
    axes[1, 0].set_xlabel('Threshold')
    axes[1, 0].set_ylabel('Score')
    axes[1, 0].set_title('Metrics vs. Threshold')
    axes[1, 0].legend()
    
    # 5. Probability Distribution
    axes[1, 1].hist(y_test_pred_proba[y_test == 0], bins=25, alpha=0.5, label='Non-Fraud', color='blue')
    axes[1, 1].hist(y_test_pred_proba[y_test == 1], bins=25, alpha=0.5, label='Fraud', color='red')
    axes[1, 1].axvline(x=optimal_threshold, color='r', linestyle='--', label=f'Optimal Threshold ({optimal_threshold:.3f})')
    axes[1, 1].set_xlabel('Predicted Probability')
    axes[1, 1].set_ylabel('Frequency')
    axes[1, 1].set_title('Probability Distribution')
    axes[1, 1].legend()
    
    # 6. Calibration Curve
    prob_true, prob_pred = calibration_curve(y_test, y_test_pred_proba, n_bins=10)
    axes[1, 2].plot(prob_pred, prob_true, marker='o', linewidth=1, label='Model')
    axes[1, 2].plot([0, 1], [0, 1], linestyle='--', label='Perfectly calibrated')
    axes[1, 2].set_xlabel('Mean predicted probability')
    axes[1, 2].set_ylabel('Fraction of positives')
    axes[1, 2].set_title('Calibration Curve')
    axes[1, 2].legend(loc='upper left')
    
    plt.tight_layout()
    st.pyplot(fig)


    # Performance metrics comparison 
    st.subheader("Model Information")
    st.write(f"Model trained on: {model_data['training_date']}")
    st.write(f"Model name: {model_data['model_name']}")


    
