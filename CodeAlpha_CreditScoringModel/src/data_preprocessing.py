"""Data loading and preprocessing helpers for the Credit Scoring Model.

The project uses the German Credit Data dataset from OpenML. The target is
converted into a binary classification label:

- good credit: 1
- bad credit: 0
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_DIR = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "data" / "processed"
REAL_DATA_PATH = RAW_DATA_DIR / "german_credit_data_real.csv"
SYNTHETIC_DATA_PATH = RAW_DATA_DIR / "german_credit_data.csv"
RANDOM_STATE = 42
TEST_SIZE = 0.2
TARGET_COLUMN_NAMES = ["class", "target", "credit_risk", "risk"]
TARGET_MAPPING = {
    "good": 1,
    "bad": 0,
    "1": 1,
    "0": 0,
    "1.0": 1,
    "0.0": 0,
    1: 1,
    0: 0,
}


def find_target_column(data):
    """Find the target column using common credit dataset target names."""
    lower_case_columns = {column.lower(): column for column in data.columns}

    for target_name in TARGET_COLUMN_NAMES:
        if target_name in lower_case_columns:
            return lower_case_columns[target_name]

    raise ValueError(
        "Could not find a target column in the local CSV. "
        "Expected one of: class, target, credit_risk, risk."
    )


def convert_target_to_binary(y):
    """Convert common credit target values into 1 for good and 0 for bad."""
    normalized_target = y.astype(str).str.strip().str.lower()
    binary_target = normalized_target.map(TARGET_MAPPING)

    if binary_target.isna().any():
        invalid_values = sorted(normalized_target[binary_target.isna()].unique())
        raise ValueError(
            "Target column contains unsupported values. "
            f"Expected good/bad or 1/0, but found: {invalid_values}"
        )

    return binary_target.astype(int)


def load_local_credit_data(csv_path):
    """Load German Credit Data from a local CSV file."""
    data = pd.read_csv(csv_path)
    target_column = find_target_column(data)

    X = data.drop(columns=target_column)
    y = convert_target_to_binary(data[target_column])

    return X, y


def load_openml_credit_data():
    """Load German Credit Data from OpenML and cache it locally."""
    credit_data = fetch_openml(
        name="credit-g",
        version=1,
        as_frame=True,
    )

    X = credit_data.data.copy()
    y = convert_target_to_binary(credit_data.target.copy())

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    raw_data = X.copy()
    raw_data["target"] = y
    raw_data.to_csv(REAL_DATA_PATH, index=False)

    return X, y


def load_credit_data():
    """Load real local data first, then OpenML, then synthetic backup data."""
    if REAL_DATA_PATH.exists():
        return load_local_credit_data(REAL_DATA_PATH)

    try:
        return load_openml_credit_data()
    except Exception as error:
        if SYNTHETIC_DATA_PATH.exists():
            print(
                "Warning: Real dataset was unavailable. "
                "Using synthetic testing dataset instead."
            )
            return load_local_credit_data(SYNTHETIC_DATA_PATH)

        raise RuntimeError(
            "Could not load the German Credit Data dataset. "
            "Please either connect to the internet so the project can download "
            "the dataset from OpenML, or manually place the German Credit dataset "
            f"CSV at {REAL_DATA_PATH}."
        ) from error


def get_column_types(X):
    """Identify categorical and numerical feature columns."""
    categorical_columns = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_columns = X.select_dtypes(exclude=["object", "category"]).columns.tolist()
    return categorical_columns, numerical_columns


def create_preprocessor(categorical_columns, numerical_columns):
    """Create a ColumnTransformer for categorical and numerical features."""
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")
    numerical_transformer = StandardScaler()

    preprocessor = ColumnTransformer(
        transformers=[
            ("categorical", categorical_transformer, categorical_columns),
            ("numerical", numerical_transformer, numerical_columns),
        ]
    )

    return preprocessor


def split_data(X, y):
    """Split features and target into stratified train and test sets."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def save_processed_splits(X_train, X_test, y_train, y_test):
    """Save train and test splits for easier inspection and evaluation reuse."""
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)

    train_data = X_train.copy()
    train_data["target"] = y_train

    test_data = X_test.copy()
    test_data["target"] = y_test

    train_path = PROCESSED_DATA_DIR / "train_data.csv"
    test_path = PROCESSED_DATA_DIR / "test_data.csv"

    train_data.to_csv(train_path, index=False)
    test_data.to_csv(test_path, index=False)

    return train_path, test_path


def load_and_prepare_data(save_splits=False):
    """Load data, identify columns, create preprocessor, and split the dataset."""
    X, y = load_credit_data()
    categorical_columns, numerical_columns = get_column_types(X)
    preprocessor = create_preprocessor(categorical_columns, numerical_columns)
    X_train, X_test, y_train, y_test = split_data(X, y)

    if save_splits:
        save_processed_splits(X_train, X_test, y_train, y_test)

    return X_train, X_test, y_train, y_test, preprocessor


def main():
    """Run preprocessing and save train/test splits."""
    X_train, X_test, y_train, y_test, _ = load_and_prepare_data(save_splits=True)

    print("German Credit Data loaded and split successfully.")
    print(f"Training rows: {len(X_train)}")
    print(f"Testing rows: {len(X_test)}")
    print(f"Positive class rate in training data: {y_train.mean():.3f}")
    print(f"Positive class rate in testing data: {y_test.mean():.3f}")
    print(f"Processed files saved in: {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    main()
