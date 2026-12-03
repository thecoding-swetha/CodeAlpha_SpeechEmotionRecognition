
from pathlib import Path
import csv

# Project folder paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_DIR / "data"
OUTPUT_PATH = PROJECT_DIR / "outputs"

# Emotion labels used in the RAVDESS dataset
EMOTIONS = {
    "01": "neutral",
    "02": "calm",
    "03": "happy",
    "04": "sad",
    "05": "angry",
    "06": "fearful",
    "07": "disgust",
    "08": "surprised"
}


# Extract emotion and actor information from filename
def extract_labels(filename):

    parts = Path(filename).stem.split("-")

    if len(parts) != 7:
        return None

    # Select audio-only speech recordings
    if parts[0] != "03" or parts[1] != "01":
        return None

    emotion_code = parts[2]
    actor_code = parts[6]

    if emotion_code not in EMOTIONS:
        return None

    return {
        "emotion_code": emotion_code,
        "emotion": EMOTIONS[emotion_code],
        "actor_id": int(actor_code)
    }


# Load and scan the dataset
def load_dataset():

    records = []
    invalid_files = 0

    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Dataset folder not found: {DATASET_PATH}"
        )

    for file_path in DATASET_PATH.rglob("*.wav"):

        labels = extract_labels(file_path.name)

        if labels is None:
            invalid_files += 1
            continue

        record = {
            "file_path": str(file_path),
            **labels
        }

        records.append(record)

    if not records:
        raise ValueError(
            "No valid RAVDESS speech audio files found."
        )

    records.sort(
        key=lambda item: (item["actor_id"], item["emotion_code"])
    )

    return records, invalid_files


# Save dataset information as CSV
def save_metadata(records):

    OUTPUT_PATH.mkdir(exist_ok=True)

    csv_path = OUTPUT_PATH / "metadata.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        fieldnames = [
            "file_path",
            "emotion_code",
            "emotion",
            "actor_id"
        ]

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()
        writer.writerows(records)

    print("\nMetadata saved successfully!")
    print("Location:", csv_path)


# Main program
if __name__ == "__main__":

    dataset, invalid_files = load_dataset()

    print("\nDataset loaded successfully!")
    print("Total valid audio files:", len(dataset))
    print("Invalid or unsupported WAV files:", invalid_files)

    # Count recordings for each emotion
    print("\nEmotion distribution:")

    emotion_counts = {}

    for record in dataset:
        emotion = record["emotion"]
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    for emotion, count in sorted(emotion_counts.items()):
        print(emotion, ":", count)

    # Count unique actors
    actors = set(record["actor_id"] for record in dataset)

    print("\nNumber of actors:", len(actors))

    print("\nFirst five records:")
    for record in dataset[:5]:
        print(record)

    save_metadata(dataset)
