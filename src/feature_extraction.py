
from pathlib import Path
import numpy as np
import librosa
import csv

# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_DIR / "data"
OUTPUT_PATH = PROJECT_DIR / "outputs"

# Number of MFCC coefficients
N_MFCC = 40


def extract_mfcc(file_path):

    # Load audio
    audio, sample_rate = librosa.load(
        file_path,
        sr=22050,
        duration=3,
        offset=0.5
    )

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sample_rate,
        n_mfcc=N_MFCC
    )

    # Calculate mean across time
    mfcc_features = np.mean(mfcc.T, axis=0)

    return mfcc_features


def main():

    metadata_path = OUTPUT_PATH / "metadata.csv"

    if not metadata_path.exists():
        raise FileNotFoundError(
            "metadata.csv not found. Run preprocessing.py first."
        )

    records = []

    with open(metadata_path, "r", encoding="utf-8") as file:
        reader = csv.DictReader(file)

        for row in reader:
            records.append(row)

    features = []
    labels = []

    print("Starting MFCC feature extraction...")

    for index, record in enumerate(records):

        file_path = record["file_path"]

        mfcc = extract_mfcc(file_path)

        features.append(mfcc)
        labels.append(record["emotion"])

        if (index + 1) % 100 == 0:
            print(f"Processed {index + 1}/{len(records)} files")

    # Convert lists into NumPy arrays
    X = np.array(features)
    y = np.array(labels)

    # Create output folder
    OUTPUT_PATH.mkdir(exist_ok=True)

    # Save features and labels
    np.save(OUTPUT_PATH / "mfcc_features.npy", X)
    np.save(OUTPUT_PATH / "emotion_labels.npy", y)

    print("\nFeature extraction completed!")
    print("Feature shape:", X.shape)
    print("Label shape:", y.shape)


if __name__ == "__main__":
    main()
