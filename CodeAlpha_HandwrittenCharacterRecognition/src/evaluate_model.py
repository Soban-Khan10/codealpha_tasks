"""Evaluate the saved MNIST CNN model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras.losses import sparse_categorical_crossentropy
from tensorflow.keras.models import load_model

from data_preprocessing import NUM_CLASSES, load_preprocessed_data
from train_model import MODEL_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
CONFUSION_MATRIX_PATH = RESULTS_DIR / "confusion_matrix.png"
CLASSIFICATION_REPORT_PATH = RESULTS_DIR / "classification_report.txt"


def save_confusion_matrix(y_true, y_pred):
    """Save the confusion matrix as an image."""
    matrix = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(8, 6))
    plt.imshow(matrix, interpolation="nearest", cmap="Blues")
    plt.title("MNIST Confusion Matrix")
    plt.colorbar()
    tick_marks = np.arange(NUM_CLASSES)
    plt.xticks(tick_marks, tick_marks)
    plt.yticks(tick_marks, tick_marks)
    plt.xlabel("Predicted Label")
    plt.ylabel("Actual Label")

    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            plt.text(
                column,
                row,
                matrix[row, column],
                ha="center",
                va="center",
                color="white" if matrix[row, column] > matrix.max() / 2 else "black",
            )

    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_PATH, dpi=300)
    plt.close()


def main():
    """Evaluate the trained CNN and save result files."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train_model.py` first.")

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    _, _, X_test, y_test = load_preprocessed_data(categorical_labels=False)
    model = load_model(MODEL_PATH, compile=False)

    y_probabilities = model(X_test, training=False).numpy()
    y_pred = np.argmax(y_probabilities, axis=1)
    test_loss = float(np.mean(sparse_categorical_crossentropy(y_test, y_probabilities)))
    test_accuracy = float(np.mean(y_pred == y_test))

    report = classification_report(y_test, y_pred, digits=4)

    print(f"Test Loss: {test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.4f}")
    print("\nClassification Report:")
    print(report)

    save_confusion_matrix(y_test, y_pred)

    with open(CLASSIFICATION_REPORT_PATH, "w", encoding="utf-8") as report_file:
        report_file.write(f"Test Loss: {test_loss:.4f}\n")
        report_file.write(f"Test Accuracy: {test_accuracy:.4f}\n\n")
        report_file.write(report)

    print(f"Confusion matrix saved to: {CONFUSION_MATRIX_PATH}")
    print(f"Classification report saved to: {CLASSIFICATION_REPORT_PATH}")


if __name__ == "__main__":
    main()
