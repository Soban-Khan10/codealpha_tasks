# CodeAlpha Handwritten Character Recognition

## Internship

CodeAlpha Machine Learning Internship

## Task 3: Handwritten Character Recognition

This project satisfies **Task 3: Handwritten Character Recognition** for the CodeAlpha Machine Learning Internship.

## Objective

Build a deep learning project that recognizes handwritten digits from image data.

This project uses MNIST first because it is simple, reliable, and easy to run. MNIST contains grayscale handwritten digit images from `0` to `9`.

## Dataset

The project uses the MNIST dataset from TensorFlow/Keras:

```python
tensorflow.keras.datasets.mnist.load_data()
```

MNIST includes:

- 60,000 training images
- 10,000 testing images
- Image size: 28 x 28 pixels
- Classes: digits `0` through `9`

The dataset downloads automatically the first time the preprocessing, training, evaluation, or prediction script runs.

## Project Workflow

1. Load the MNIST dataset from TensorFlow/Keras.
2. Normalize image pixel values from `0-255` to `0-1`.
3. Reshape images to CNN format: `(28, 28, 1)`.
4. Build a Convolutional Neural Network.
5. Train the CNN on MNIST training images.
6. Evaluate the trained model on MNIST test images.
7. Save the trained model in the `models/` folder.
8. Save plots and evaluation reports in the `results/` folder.
9. Run a sample prediction from the MNIST test set.

## CNN Model Architecture

The CNN uses a simple beginner-friendly architecture:

- Conv2D
- MaxPooling2D
- Conv2D
- MaxPooling2D
- Flatten
- Dense
- Dropout
- Dense output layer with softmax for 10 digit classes

The model is compiled with:

- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Metric: Accuracy

## Image Preprocessing

The preprocessing steps include:

- Load MNIST image data.
- Normalize pixel values to the range `0-1`.
- Reshape images from `(28, 28)` to `(28, 28, 1)`.
- Keep labels as integer classes for sparse categorical crossentropy.
- Save a sample digit grid to `results/sample_digits.png`.

## Evaluation Metrics

The trained model is evaluated using:

- Accuracy
- Loss
- Confusion Matrix
- Classification Report
- Precision
- Recall
- F1-Score

## Current Results

The latest saved CNN model was trained for 5 epochs on MNIST.

- Test Accuracy: `0.9894`
- Test Loss: `0.0301`

## Project Structure

```text
CodeAlpha_HandwrittenCharacterRecognition/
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

Train the CNN model:

```bash
python src/train_model.py
```

Evaluate the trained model:

```bash
python src/evaluate_model.py
```

Run an example prediction:

```bash
python src/predict.py
```

## Expected Outputs

After training and evaluation, the project saves:

- Trained CNN model: `models/mnist_cnn_model.h5`
- Sample digit grid: `results/sample_digits.png`
- Training accuracy plot: `results/training_accuracy.png`
- Training loss plot: `results/training_loss.png`
- Confusion matrix plot: `results/confusion_matrix.png`
- Classification report: `results/classification_report.txt`
- Sample prediction image: `results/sample_prediction.png`

## Note

A LinkedIn video explanation may be added later only if required by the internship submission process. It is not included in the current project scope.
