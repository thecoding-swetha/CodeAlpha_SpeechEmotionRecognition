
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import (
    Conv1D,
    MaxPooling1D,
    Flatten,
    Dense,
    Dropout,
    BatchNormalization
)

def build_cnn_model(input_shape=(40, 1), num_classes=8):

    model = Sequential([
        Conv1D(
            32,
            kernel_size=3,
            activation="relu",
            input_shape=input_shape
        ),

        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Conv1D(
            64,
            kernel_size=3,
            activation="relu"
        ),

        BatchNormalization(),
        MaxPooling1D(pool_size=2),

        Flatten(),

        Dense(128, activation="relu"),
        Dropout(0.4),

        Dense(num_classes, activation="softmax")
    ])

    model.compile(
        optimizer="adam",
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"]
    )

    return model


if __name__ == "__main__":
    model = build_cnn_model()
    model.summary()
