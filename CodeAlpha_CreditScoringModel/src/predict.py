"""Make example predictions with the saved credit scoring model."""

from pathlib import Path

import joblib
import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_ROOT / "models" / "best_credit_scoring_model.joblib"


def predict_creditworthiness(applicant_data):
    """Predict whether an applicant is likely creditworthy.

    Args:
        applicant_data: A dictionary containing one applicant record.

    Returns:
        A dictionary with the predicted label and creditworthy probability.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Saved model not found. Run `python src/train_model.py` before prediction."
        )

    model = joblib.load(MODEL_PATH)
    applicant_df = pd.DataFrame([applicant_data])

    prediction = model.predict(applicant_df)[0]
    probability = model.predict_proba(applicant_df)[0][1]

    label = "Creditworthy" if prediction == 1 else "Not Creditworthy"

    return {
        "prediction": label,
        "creditworthy_probability": round(float(probability), 4),
    }


def main():
    """Run one example prediction using German Credit Data-style fields."""
    sample_applicant = {
        "checking_status": "0<=X<200",
        "duration": 24,
        "credit_history": "existing paid",
        "purpose": "radio/tv",
        "credit_amount": 2500,
        "savings_status": "<100",
        "employment": "1<=X<4",
        "installment_commitment": 2,
        "personal_status": "male single",
        "other_parties": "none",
        "residence_since": 2,
        "property_magnitude": "real estate",
        "age": 35,
        "other_payment_plans": "none",
        "housing": "own",
        "existing_credits": 1,
        "job": "skilled",
        "num_dependents": 1,
        "own_telephone": "yes",
        "foreign_worker": "yes",
    }

    result = predict_creditworthiness(sample_applicant)
    print("Example prediction:")
    print(f"Prediction: {result['prediction']}")
    print(f"Creditworthy probability: {result['creditworthy_probability']}")


if __name__ == "__main__":
    main()
