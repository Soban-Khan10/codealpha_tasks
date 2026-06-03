"""Run a sample prediction with the saved disease prediction model."""

from pathlib import Path

import joblib

from data_preprocessing import load_dataset_as_dataframe, split_features_target


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_disease_prediction_model.joblib"
LABEL_NAMES = {0: "Malignant", 1: "Benign"}


def predict_sample(sample_index=0):
    """Predict one sample from the Breast Cancer Wisconsin dataset."""
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Model not found. Run `python src/train_model.py` first.")

    data = load_dataset_as_dataframe()
    X, y = split_features_target(data)

    sample = X.iloc[[sample_index]]
    actual_label = int(y.iloc[sample_index])

    model = joblib.load(MODEL_PATH)
    predicted_label = int(model.predict(sample)[0])
    probabilities = model.predict_proba(sample)[0]
    confidence = float(probabilities[predicted_label])

    return actual_label, predicted_label, confidence


def main():
    """Print one example disease prediction."""
    actual_label, predicted_label, confidence = predict_sample(sample_index=0)

    print(f"Actual label: {LABEL_NAMES[actual_label]} ({actual_label})")
    print(f"Predicted label: {LABEL_NAMES[predicted_label]} ({predicted_label})")
    print(f"Prediction confidence: {confidence:.4f}")


if __name__ == "__main__":
    main()
