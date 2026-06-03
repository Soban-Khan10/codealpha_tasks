"""Load and preprocess MNIST image data for CNN training.

The MNIST dataset contains 28x28 grayscale images of handwritten digits from
0 to 9. This module keeps the preprocessing logic reusable for training,
evaluation, and prediction scripts.
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from tensorflow.keras.datasets import mnist
from tensorflow.keras.utils import to_categorical


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
SAMPLE_DIGITS_PATH = RESULTS_DIR / "sample_digits.png"
NUM_CLASSES = 10
IMAGE_HEIGHT = 28
IMAGE_WIDTH = 28
IMAGE_CHANNELS = 1


def load_mnist_data():
    """Load the MNIST dataset from TensorFlow/Keras."""
    return mnist.load_data()


def preprocess_images(images):
    """Normalize images and reshape them to CNN input format."""
    images = images.astype("float32") / 255.0
    return images.reshape((-1, IMAGE_HEIGHT, IMAGE_WIDTH, IMAGE_CHANNELS))


def preprocess_labels(labels, categorical=False):
    """Return labels as integers or one-hot encoded vectors."""
    if categorical:
        return to_categorical(labels, NUM_CLASSES)

    return labels


def load_preprocessed_data(categorical_labels=False):
    """Load MNIST and return preprocessed train/test splits."""
    (X_train, y_train), (X_test, y_test) = load_mnist_data()

    X_train = preprocess_images(X_train)
    X_test = preprocess_images(X_test)
    y_train = preprocess_labels(y_train, categorical=categorical_labels)
    y_test = preprocess_labels(y_test, categorical=categorical_labels)

    return X_train, y_train, X_test, y_test


def save_sample_digits(images, labels, output_path=SAMPLE_DIGITS_PATH):
    """Save a grid of sample MNIST digit images."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    plt.figure(figsize=(8, 4))
    for index in range(10):
        plt.subplot(2, 5, index + 1)
        plt.imshow(np.squeeze(images[index]), cmap="gray")
        plt.title(f"Digit: {labels[index]}")
        plt.axis("off")

    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    """Preprocess MNIST data and save a sample digit image grid."""
    X_train, y_train, X_test, y_test = load_preprocessed_data(categorical_labels=False)
    save_sample_digits(X_train, y_train)

    print("MNIST data loaded and preprocessed successfully.")
    print(f"Training images: {X_train.shape}")
    print(f"Testing images: {X_test.shape}")
    print(f"Training labels: {y_train.shape}")
    print(f"Testing labels: {y_test.shape}")
    print(f"Sample digit grid saved to: {SAMPLE_DIGITS_PATH}")


if __name__ == "__main__":
    main()
