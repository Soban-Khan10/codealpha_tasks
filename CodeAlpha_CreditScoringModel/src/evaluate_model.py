"""Evaluate the saved best credit scoring model."""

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
METRICS_PATH = RESULTS_DIR / "best_model_metrics.csv"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
ROC_CURVE_PATH = RESULTS_DIR / "roc_curve.png"


def save_confusion_matrix(y_test, y_pred):
    """Save a confusion matrix plot for the best model."""
    matrix = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=["Bad Credit", "Good Credit"],
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title("Confusion Matrix - Best Credit Scoring Model")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()


def save_roc_curve(y_test, y_proba, roc_auc):
    """Save an ROC curve plot for the best model."""
    false_positive_rate, true_positive_rate, _ = roc_curve(y_test, y_proba)

    plt.figure(figsize=(7, 5))
    plt.plot(false_positive_rate, true_positive_rate, label=f"ROC-AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Random Classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Best Credit Scoring Model")
    plt.legend()
    plt.tight_layout()
    plt.savefig(ROC_CURVE_PATH, dpi=300)
    plt.close()


def main():
    """Load the best model, evaluate it, and save result files."""
    if not BEST_MODEL_PATH.exists():
        raise FileNotFoundError(
            "Saved model not found. Run `python src/train_model.py` before evaluation."
        )

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _, X_test, _, y_test, _ = load_and_prepare_data(save_splits=False)
    model = joblib.load(BEST_MODEL_PATH)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    roc_auc = roc_auc_score(y_test, y_proba)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc,
    }

    print("Classification report:")
    print(classification_report(y_test, y_pred, target_names=["Bad Credit", "Good Credit"]))

    pd.DataFrame([metrics]).to_csv(METRICS_PATH, index=False)
    save_confusion_matrix(y_test, y_pred)
    save_roc_curve(y_test, y_proba, roc_auc)

    print(f"Saved metrics to: {METRICS_PATH}")
    print(f"Saved confusion matrix to: {CONFUSION_MATRIX_PATH}")
    print(f"Saved ROC curve to: {ROC_CURVE_PATH}")


if __name__ == "__main__":
    main()
