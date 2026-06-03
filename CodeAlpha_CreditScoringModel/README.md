# CodeAlpha Credit Scoring Model

## Internship

CodeAlpha Machine Learning Internship

## Task 1: Credit Scoring Model

This project satisfies **Task 1: Credit Scoring Model** for the CodeAlpha Machine Learning Internship.

## Objective

Build a machine learning classification project that predicts whether a person is creditworthy or not using financial and credit-history-based features.

The target is converted into a binary classification problem:

- Good credit: `1`
- Bad credit: `0`

## Dataset

This project uses the **German Credit Data** dataset from OpenML/UCI. The dataset contains applicant financial and credit history features, such as:

- Checking account status
- Credit duration
- Credit history
- Loan purpose
- Credit amount
- Savings status
- Employment history
- Installment commitment
- Housing status
- Age
- Existing credits
- Job type

The current saved model and result files are based on the real German Credit Data dataset loaded from OpenML.

The repository also includes a small synthetic CSV sample at `data/raw/german_credit_data.csv` so the full machine learning pipeline can be tested locally without internet access. This sample is only backup testing data.

For final real-world results, use the real German Credit Data dataset from OpenML or UCI.

## Dataset Setup

The project supports three dataset loading options.

First, the scripts check for a real local CSV file at:

```text
data/raw/german_credit_data_real.csv
```

If that file is not available, the scripts try to download the German Credit Data dataset from OpenML through scikit-learn:

```python
sklearn.datasets.fetch_openml(name="credit-g", version=1, as_frame=True)
```

If OpenML is unavailable, the scripts fall back to the included synthetic testing CSV:

```text
data/raw/german_credit_data.csv
```

If this file exists, it is loaded with pandas. The target column can use one of these common names:

- `class`
- `target`
- `credit_risk`
- `risk`

The target values are converted into binary labels:

- `good` or `1` becomes `1`
- `bad` or `0` becomes `0`

For final real-world results, use `data/raw/german_credit_data_real.csv` from the real German Credit Data dataset or allow the project to download it from OpenML.

## Project Workflow

1. Load the German Credit Data dataset from `data/raw/german_credit_data_real.csv`, OpenML, or the synthetic fallback CSV.
2. Convert the target into binary labels.
3. Separate features and target.
4. Identify categorical and numerical columns.
5. Apply preprocessing with `ColumnTransformer`:
   - `OneHotEncoder` for categorical columns
   - `StandardScaler` for numerical columns
6. Split the data into training and testing sets using stratified sampling.
7. Train multiple classification models with sklearn `Pipeline`.
8. Compare models using classification metrics.
9. Save the best model in the `models/` folder.
10. Save metrics and plots in the `results/` folder.

## Models Used

- Logistic Regression
- Decision Tree Classifier
- Random Forest Classifier

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- Confusion Matrix
- ROC-AUC

The best model is selected mainly using F1-Score and ROC-AUC.

## Final Results

The latest saved results were generated using the real German Credit Data dataset from OpenML with 1000 records.

- Best model: Random Forest Classifier
- Accuracy: `0.775`
- Precision: `0.798742`
- Recall: `0.907143`
- F1-Score: `0.849498`
- ROC-AUC: `0.802976`

## Project Structure

```text
CodeAlpha_CreditScoringModel/
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   ├── data_preprocessing.py
│   ├── train_model.py
│   ├── evaluate_model.py
│   └── predict.py
├── models/
├── results/
├── README.md
├── requirements.txt
└── .gitignore
```

## How To Run The Project

Create and activate a virtual environment:

```bash
python -m venv .venv
source .venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run preprocessing only:

```bash
python src/data_preprocessing.py
```

Train and compare models:

```bash
python src/train_model.py
```

Evaluate the saved best model:

```bash
python src/evaluate_model.py
```

Run an example prediction:

```bash
python src/predict.py
```

## Expected Outputs

After training and evaluation, the project saves:

- Best trained model: `models/best_credit_scoring_model.joblib`
- Model comparison metrics: `results/model_comparison.csv`
- Best model metrics: `results/best_model_metrics.csv`
- Confusion matrix plot: `results/confusion_matrix.png`
- ROC curve plot: `results/roc_curve.png`
- Processed train/test splits in `data/processed/`
