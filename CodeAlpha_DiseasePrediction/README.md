# CodeAlpha Disease Prediction

## Internship

CodeAlpha Machine Learning Internship

## Task 4: Disease Prediction from Medical Data

This project satisfies **Task 4: Disease Prediction from Medical Data** for the CodeAlpha Machine Learning Internship.

## Objective

Build a machine learning classification project that predicts whether a tumor case is malignant or benign using structured medical features.

## Dataset

The project uses the **Breast Cancer Wisconsin** dataset from scikit-learn:

```python
sklearn.datasets.load_breast_cancer()
```

This is a real medical dataset built into scikit-learn, so no external download is required.
Because the dataset is loaded directly from scikit-learn, the `data/raw/` folder may be empty except for `.gitkeep`. Processed train/test CSV files are generated in `data/processed/` when the preprocessing or training script runs.

Target labels:

- `0` = malignant
- `1` = benign

## Medical Features

The dataset includes diagnosis-related measurements computed from breast mass cell nuclei images. Example feature groups include:

- Radius
- Texture
- Perimeter
- Area
- Smoothness
- Compactness
- Concavity
- Concave points
- Symmetry
- Fractal dimension

Each feature is provided with mean, standard error, and worst-value variants.

## Project Workflow

1. Load the Breast Cancer Wisconsin dataset.
2. Convert the dataset into a pandas DataFrame.
3. Split features and target labels.
4. Create a stratified train/test split.
5. Scale numerical features using `StandardScaler`.
6. Train multiple classification models.
7. Compare model performance using standard classification metrics.
8. Save the best model in the `models/` folder.
9. Save evaluation reports and plots in the `results/` folder.
10. Run a sample prediction using the saved model.

## Models Used

- Logistic Regression
- Support Vector Machine
- Decision Tree Classifier
- Random Forest Classifier

## Evaluation Metrics

The models are evaluated using:

- Accuracy
- Precision
- Recall
- F1-Score
- ROC-AUC
- Confusion Matrix
- Classification Report

The best model is selected mainly using F1-Score and ROC-AUC.

## Current Results

The latest saved results were generated using the Breast Cancer Wisconsin dataset from scikit-learn.

- Best model: Logistic Regression
- Accuracy: `0.982456`
- Precision: `0.986111`
- Recall: `0.986111`
- F1-Score: `0.986111`
- ROC-AUC: `0.995370`

## Project Structure

```text
CodeAlpha_DiseasePrediction/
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

Run a sample prediction:

```bash
python src/predict.py
```

## Expected Outputs

After training and evaluation, the project saves:

- Best trained model: `models/best_disease_prediction_model.joblib`
- Processed training data: `data/processed/train_data.csv`
- Processed testing data: `data/processed/test_data.csv`
- Model comparison metrics: `results/model_comparison.csv`
- Best model metrics: `results/best_model_metrics.csv`
- Confusion matrix plot: `results/confusion_matrix.png`
- ROC curve plot: `results/roc_curve.png`
- Classification report: `results/classification_report.txt`
