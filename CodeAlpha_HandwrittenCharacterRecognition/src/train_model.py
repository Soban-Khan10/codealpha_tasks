"""Train a CNN model for MNIST handwritten digit recognition."""

from pathlib import Path

import matplotlib.pyplot as plt
from tensorflow.keras.layers import Conv2D, Dense, Dropout, Flatten, Input, MaxPooling2D
from tensorflow.keras.models import Sequential

from data_preprocessing import NUM_CLASSES, load_preprocessed_data, save_sample_digits


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
RESULTS_DIR = PROJECT_ROOT / "results"
MODEL_PATH = MODELS_DIR / "mnist_cnn_model.h5"
TRAINING_ACCURACY_PATH = RESULTS_DIR / "training_accuracy.png"
TRAINING_LOSS_PATH = RESULTS_DIR / "training_loss.png"
EPOCHS = 5
BATCH_SIZE = 128


def build_cnn_model(input_shape=(28, 28, 1)):
    """Build a simple CNN for MNIST digit classification."""
    model = Sequential(
        [
            Input(shape=input_shape),
            Conv2D(32, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Conv2D(64, (3, 3), activation="relu"),
            MaxPooling2D((2, 2)),
            Flatten(),
            Dense(128, activation="relu"),
            Dropout(0.5),
            Dense(NUM_CLASSES, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )

    return model


def save_training_plot(history, metric, validation_metric, title, ylabel, output_path):
    """Save a training history plot for one metric."""
    plt.figure(figsize=(7, 5))
    plt.plot(history.history[metric], label="Training")
    plt.plot(history.history[validation_metric], label="Validation")
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel(ylabel)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def main():
    """Train the CNN model and save model/history artifacts."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    X_train, y_train, X_test, y_test = load_preprocessed_data(categorical_labels=False)
    save_sample_digits(X_train, y_train)

    model = build_cnn_model(input_shape=X_train.shape[1:])
    model.summary()

    history = model.fit(
        X_train,
        y_train,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_data=(X_test, y_test),
    )

    model.save(MODEL_PATH)

    save_training_plot(
        history,
        metric="accuracy",
        validation_metric="val_accuracy",
        title="CNN Training Accuracy",
        ylabel="Accuracy",
        output_path=TRAINING_ACCURACY_PATH,
    )
    save_training_plot(
        history,
        metric="loss",
        validation_metric="val_loss",
        title="CNN Training Loss",
        ylabel="Loss",
        output_path=TRAINING_LOSS_PATH,
    )

    print(f"Model saved to: {MODEL_PATH}")
    print(f"Training accuracy plot saved to: {TRAINING_ACCURACY_PATH}")
    print(f"Training loss plot saved to: {TRAINING_LOSS_PATH}")


if __name__ == "__main__":
    main()
