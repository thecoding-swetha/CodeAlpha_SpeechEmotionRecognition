
from pathlib import Path
import numpy as np
from sklearn.model_selection import GroupShuffleSplit
from sklearn.preprocessing import LabelEncoder, StandardScaler

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
OUTPUT_PATH = PROJECT_DIR / "outputs"


def main():

    print("Loading extracted MFCC features...")

    # Load features and emotion labels
    X = np.load(OUTPUT_PATH / "mfcc_features.npy")
    y = np.load(OUTPUT_PATH / "emotion_labels.npy")

    # Load actor IDs from metadata
    import csv

    with open(OUTPUT_PATH / "metadata.csv", "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        actor_ids = np.array([
            int(row["actor_id"]) for row in reader
        ])

    # Convert emotion names into numbers
    encoder = LabelEncoder()
    y = encoder.fit_transform(y)

    # First split: 80% training, 20% temporary
    first_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=42
    )

    train_idx, temp_idx = next(
        first_split.split(X, y, groups=actor_ids)
    )

    # Second split: temporary into validation and testing
    second_split = GroupShuffleSplit(
        n_splits=1,
        test_size=0.50,
        random_state=42
    )

    val_relative, test_relative = next(
        second_split.split(
            X[temp_idx],
            y[temp_idx],
            groups=actor_ids[temp_idx]
        )
    )

    val_idx = temp_idx[val_relative]
    test_idx = temp_idx[test_relative]

    # Create datasets
    X_train, X_val, X_test = (
        X[train_idx],
        X[val_idx],
        X[test_idx]
    )

    y_train, y_val, y_test = (
        y[train_idx],
        y[val_idx],
        y[test_idx]
    )

    # Scale features using training data only
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # Save prepared datasets
    np.save(OUTPUT_PATH / "X_train.npy", X_train)
    np.save(OUTPUT_PATH / "X_val.npy", X_val)
    np.save(OUTPUT_PATH / "X_test.npy", X_test)

    np.save(OUTPUT_PATH / "y_train.npy", y_train)
    np.save(OUTPUT_PATH / "y_val.npy", y_val)
    np.save(OUTPUT_PATH / "y_test.npy", y_test)

    np.save(OUTPUT_PATH / "emotion_classes.npy", encoder.classes_)

    # Save scaler for later predictions
    import joblib
    joblib.dump(scaler, OUTPUT_PATH / "scaler.pkl")

    print("\nDataset splitting completed!")
    print("Training samples:", len(X_train))
    print("Validation samples:", len(X_val))
    print("Testing samples:", len(X_test))

    # Verify that actors do not overlap
    train_actors = set(actor_ids[train_idx])
    val_actors = set(actor_ids[val_idx])
    test_actors = set(actor_ids[test_idx])

    print("\nActor overlap checks:")
    print("Train and validation:", train_actors & val_actors)
    print("Train and test:", train_actors & test_actors)
    print("Validation and test:", val_actors & test_actors)


if __name__ == "__main__":
    main()
