
from pathlib import Path
import csv
import numpy as np
import librosa

# Project folders
PROJECT_DIR = Path(__file__).resolve().parents[1]
METADATA_PATH = PROJECT_DIR / "outputs" / "metadata.csv"
OUTPUT_PATH = PROJECT_DIR / "outputs"

# Audio settings
SAMPLE_RATE = 22050
N_MFCC = 40
MAX_FRAMES = 130

# Read metadata
records = []

with open(METADATA_PATH, "r", encoding="utf-8") as file:
    reader = csv.DictReader(file)
    records = list(reader)

features = []
labels = []
actor_ids = []

print("Extracting sequence-based MFCC features...")

for index, record in enumerate(records):

    audio_path = record["file_path"]

    # Load audio
    audio, sr = librosa.load(
        audio_path,
        sr=SAMPLE_RATE,
        duration=3,
        offset=0.5
    )

    # Extract MFCC features
    mfcc = librosa.feature.mfcc(
        y=audio,
        sr=sr,
        n_mfcc=N_MFCC
    )

    # Keep the same number of frames
    if mfcc.shape[1] < MAX_FRAMES:
        padding = MAX_FRAMES - mfcc.shape[1]
        mfcc = np.pad(mfcc, ((0, 0), (0, padding)))
    else:
        mfcc = mfcc[:, :MAX_FRAMES]

    # Change shape to (time, MFCC coefficients)
    mfcc = mfcc.T

    features.append(mfcc)
    labels.append(record["emotion"])
    actor_ids.append(int(record["actor_id"]))

    if (index + 1) % 100 == 0:
        print(f"Processed {index + 1}/{len(records)} files")

# Convert to NumPy arrays
X = np.array(features, dtype=np.float32)
y = np.array(labels)
actors = np.array(actor_ids)

# Save output files
OUTPUT_PATH.mkdir(exist_ok=True)

np.save(OUTPUT_PATH / "mfcc_sequences.npy", X)
np.save(OUTPUT_PATH / "sequence_labels.npy", y)
np.save(OUTPUT_PATH / "sequence_actor_ids.npy", actors)

print("\nFeature extraction completed!")
print("Feature shape:", X.shape)
print("Label shape:", y.shape)
print("Actor shape:", actors.shape)
