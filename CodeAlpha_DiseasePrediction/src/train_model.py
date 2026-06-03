"""Train and compare disease prediction classification models."""

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from data_preprocessing import RANDOM_STATE, load_and_prepare_data


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
BEST_MODEL_PATH = MODELS_DIR / "best_disease_prediction_model.joblib"
MODEL_COMPARISON_PATH = RESULTS_DIR / "model_comparison.csv"


def build_models():
    """Create classification model pipelines."""
    return {
        "Logistic Regression": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Support Vector Machine": Pipeline(
            steps=[
                ("scaler", StandardScaler()),
                ("classifier", SVC(kernel="rbf", probability=True, random_state=RANDOM_STATE)),
            ]
        ),
        "Decision Tree": Pipeline(
            steps=[
                ("classifier", DecisionTreeClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                (
                    "classifier",
                    RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
                ),
            ]
        ),
    }


def evaluate_model(model, X_test, y_test):
    """Calculate classification metrics for a fitted model."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred),
        "recall": recall_score(y_test, y_pred),
        "f1_score": f1_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_proba),
    }


def select_best_model(results):
    """Select the best model using F1-score first, then ROC-AUC."""
    return max(results, key=lambda result: (result["f1_score"], result["roc_auc"]))


def main():
    """Train all models, compare them, and save the best model."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, X_test, y_train, y_test, _ = load_and_prepare_data(save_splits=True)
    models = build_models()

    results = []
    fitted_models = {}

    for model_name, model in models.items():
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)

        metrics = evaluate_model(model, X_test, y_test)
        metrics["model"] = model_name
        results.append(metrics)
        fitted_models[model_name] = model

    results_df = pd.DataFrame(results)
    results_df = results_df[["model", "accuracy", "precision", "recall", "f1_score", "roc_auc"]]
    results_df.to_csv(MODEL_COMPARISON_PATH, index=False)

    best_result = select_best_model(results)
    best_model_name = best_result["model"]
    best_model = fitted_models[best_model_name]
    joblib.dump(best_model, BEST_MODEL_PATH)

    print("\nModel comparison:")
    print(results_df.to_string(index=False))
    print(f"\nBest model: {best_model_name}")
    print(f"Saved best model to: {BEST_MODEL_PATH}")
    print(f"Saved model comparison to: {MODEL_COMPARISON_PATH}")


if __name__ == "__main__":
    main()
