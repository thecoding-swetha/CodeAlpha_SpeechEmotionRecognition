from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras import layers, models, callbacks
from preprocessing import load_or_extract_dataset

PROJECT_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = PROJECT_DIR / "models" / "lstm_ser_model.keras"


def build_lstm(input_shape, num_classes):
    model = models.Sequential([
        layers.Input(shape=input_shape),
        layers.LSTM(128, return_sequences=True),
        layers.Dropout(0.3),
        layers.LSTM(64),
        layers.Dropout(0.3),
        layers.Dense(64, activation="relu"),
        layers.Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )
    return model


if __name__ == "__main__":
    print("Loading cached dataset...")
    X, y, actors = load_or_extract_dataset()

    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # Transpose (1440, 40, 130) -> (1440, 130, 40) so LSTM reads 130 time steps
    X_lstm = np.transpose(X, (0, 2, 1))

    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
    train_idx, test_idx = next(gss.split(X_lstm, y_encoded, groups=actors))

    X_train, X_test = X_lstm[train_idx], X_lstm[test_idx]
    y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

    model = build_lstm(input_shape=X_train.shape[1:], num_classes=len(le.classes_))

    early_stop = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=8,
        restore_best_weights=True
    )

    print("Training LSTM model...")
    model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        epochs=50,
        batch_size=32,
        callbacks=[early_stop]
    )

    loss, acc = model.evaluate(X_test, y_test, verbose=0)
    print(f"LSTM Test Accuracy (unseen actors): {acc:.2%}")

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(MODEL_PATH)
    print(f"Model saved successfully to {MODEL_PATH}")