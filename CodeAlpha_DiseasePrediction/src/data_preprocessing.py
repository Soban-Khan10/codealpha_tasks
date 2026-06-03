"""Load and preprocess the Breast Cancer Wisconsin dataset.

The target labels from scikit-learn are:

- 0: malignant
- 1: benign

This module provides reusable functions for training, evaluation, and
prediction scripts.
"""

from pathlib import Path

import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN = "target"


def load_dataset_as_dataframe():
    """Load the dataset and return it as a pandas DataFrame."""
    dataset = load_breast_cancer()
    data = pd.DataFrame(dataset.data, columns=dataset.feature_names)
    data[TARGET_COLUMN] = dataset.target
    return data


def split_features_target(data):
    """Separate medical features from the target label."""
    X = data.drop(columns=TARGET_COLUMN)
    y = data[TARGET_COLUMN]
    return X, y


def split_data(X, y):
    """Create a stratified train/test split."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def scale_features(X_train, X_test):
    """Scale numerical features using StandardScaler."""
    scaler = StandardScaler()
    X_train_scaled = pd.DataFrame(
        scaler.fit_transform(X_train),
        columns=X_train.columns,
        index=X_train.index,
    )
    X_test_scaled = pd.DataFrame(
        scaler.transform(X_test),
        columns=X_test.columns,
        index=X_test.index,
    )
    return X_train_scaled, X_test_scaled, scaler


def save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test):
    """Save scaled train/test data to CSV files."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_data = X_train_scaled.copy()
    train_data[TARGET_COLUMN] = y_train.values

    test_data = X_test_scaled.copy()
    test_data[TARGET_COLUMN] = y_test.values

    train_path = PROCESSED_DATA_DIR / "train_data.csv"
    test_path = PROCESSED_DATA_DIR / "test_data.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    return train_path, test_path


def load_and_prepare_data(save_splits=False):
    """Load, split, scale, and optionally save processed data."""
    data = load_dataset_as_dataframe()
    X, y = split_features_target(data)
    X_train, X_test, y_train, y_test = split_data(X, y)
    X_train_scaled, X_test_scaled, scaler = scale_features(X_train, X_test)

    if save_splits:
        save_processed_data(X_train_scaled, X_test_scaled, y_train, y_test)

    return X_train, X_test, y_train, y_test, scaler


def main():
    """Run preprocessing and save processed train/test CSV files."""
    X_train, X_test, y_train, y_test, _ = load_and_prepare_data(save_splits=True)

    print("Breast Cancer Wisconsin dataset loaded successfully.")
    print("Target labels: 0 = malignant, 1 = benign")
    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples: {len(X_test)}")
    print(f"Training class distribution:\n{y_train.value_counts().sort_index()}")
    print(f"Testing class distribution:\n{y_test.value_counts().sort_index()}")
    print(f"Processed files saved in: {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
