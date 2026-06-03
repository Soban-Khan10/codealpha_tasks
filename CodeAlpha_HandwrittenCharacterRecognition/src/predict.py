"""Run a sample MNIST digit prediction with the saved CNN model."""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.models import load_model

from data_preprocessing import load_preprocessed_data
from train_model import MODEL_PATH


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLE_PREDICTION_PATH = RESULTS_DIR / "sample_prediction.png"


def save_prediction_image(image, actual_label, predicted_label, confidence):
    """Save the image used for the sample prediction."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(4, 4))
    plt.imshow(np.squeeze(image), cmap="gray")
    plt.title(
        f"Actual: {actual_label} | Predicted: {predicted_label}\n"
        f"Confidence: {confidence:.4f}"
    )
    plt.axis("off")
    plt.tight_layout()
    plt.savefig(SAMPLE_PREDICTION_PATH, dpi=300)
    plt.close()


def main():
    """Predict one sample digit from the MNIST test set."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train_model.py` first.")

    _, _, X_test, y_test = load_preprocessed_data(categorical_labels=False)
    model = load_model(MODEL_PATH, compile=False)

    sample_index = 0
    sample_image = X_test[sample_index]
    actual_label = int(y_test[sample_index])

    probabilities = model(sample_image.reshape(1, 28, 28, 1), training=False).numpy()[0]
    predicted_label = int(np.argmax(probabilities))
    confidence = float(np.max(probabilities))

    print(f"Actual label: {actual_label}")
    print(f"Predicted label: {predicted_label}")
    print(f"Confidence score: {confidence:.4f}")

    save_prediction_image(sample_image, actual_label, predicted_label, confidence)
    print(f"Sample prediction image saved to: {SAMPLE_PREDICTION_PATH}")


if __name__ == "__main__":
    main()
