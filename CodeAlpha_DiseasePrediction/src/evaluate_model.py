"""Evaluate the saved best disease prediction model."""

from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from data_preprocessing import load_and_prepare_data
from train_model import BEST_MODEL_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
BEST_MODEL_METRICS_PATH = RESULTS_DIR / "best_model_metrics.csv"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = RESULTS_DIR / "roc_curve.png"
CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.txt"
CLASS_NAMES = ["Malignant", "Benign"]


def save_confusion_matrix(y_test, y_pred):
    """Save a confusion matrix plot."""
    matrix = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=CLASS_NAMES)
    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Disease Prediction")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()


def save_roc_curve(y_test, y_proba, roc_auc):
    """Save an ROC curve plot."""
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Disease Prediction")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROC_CURVE_PATH, dpi=300)
    plt.close()


def main():
    """Evaluate the saved best model and save metrics/plots."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train_model.py` first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_test, _, y_test, _ = load_and_prepare_data(save_splits=False)
    model = joblib.load(BEST_MODEL_PATH)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }

    report = classification_report(y_test, y_pred, target_names=CLASS_NAMES)

    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Precision: {metrics['precision']:.4f}")
    print(f"Recall: {metrics['recall']:.4f}")
    print(f"F1-Score: {metrics['f1_score']:.4f}")
    print(f"ROC-AUC: {metrics['roc_auc']:.4f}")
    print("\nClassification Report:")
    print(report)

    pd.DataFrame([metrics]).to_csv(BEST_MODEL_METRICS_PATH, index=False)
    save_confusion_matrix(y_test, y_pred)
    save_roc_curve(y_test, y_proba, metrics["roc_auc"])

    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as report_file:
        report_file.write("Target labels: 0 = malignant, 1 = benign\n\n")
        report_file.write(report)

    print(f"Saved metrics to: {BEST_MODEL_METRICS_PATH}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")
    print(f"Saved ROC curve to: {ROC_CURVE_PATH}")
    print(f"Saved classification report to: {CLASSIFICATION_REPORT_PATH}")


if __name__ == "__main__":
    main()
