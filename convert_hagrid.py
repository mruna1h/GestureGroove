import csv
import json
import random
from pathlib import Path

from preprocess import normalize_landmarks

BASE_DIR = Path(__file__).parent
ANNOTATIONS_DIR = BASE_DIR / "data" / "external" / "hagrid" / "annotations" / "train"
OUTPUT_PATH = BASE_DIR / "data" / "external" / "hagrid" / "gestures_hagrid.csv"

LABEL_MAP = {
    "palm": 0,
    "like": 1,
    "peace": 2,
    "thumb_index": 3,
    "no_gesture": 4,
}

SAMPLES_PER_CLASS = 300
random_generator = random.Random(42)


def process_gesture(gesture, label, writer):
    file_path = ANNOTATIONS_DIR / f"{gesture}.json"
    if not file_path.exists():
        raise FileNotFoundError(f"Missing file: {file_path}")

    print(f"\nProcessing {gesture}...")
    with open(file_path, "r", encoding="utf-8") as file:
        data = json.load(file)

    records = list(data.items())
    random_generator.shuffle(records)

    saved = 0
    skipped = 0

    for sample_id, sample in records:
        if saved >= SAMPLES_PER_CLASS:
            break

        if gesture not in sample.get("labels", []):
            skipped += 1
            continue

        all_hands = sample.get("hand_landmarks")
        if not isinstance(all_hands, list) or len(all_hands) != 1:
            skipped += 1
            continue

        features = normalize_landmarks(all_hands[0])
        if features is None:
            skipped += 1
            continue

        user_id = sample.get("user_id")
        if not user_id:
            skipped += 1
            continue

        writer.writerow(features + [label, user_id, sample_id])
        saved += 1

    print(f"Saved: {saved}")
    print(f"Skipped: {skipped}")
    if saved < SAMPLES_PER_CLASS:
        print(f"WARNING: Only found {saved} valid samples for {gesture}.")

    return saved


def main():
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    columns = []
    for i in range(21):
        columns.append(f"x{i}")
        columns.append(f"y{i}")
    columns.extend(["label", "user_id", "sample_id"])

    total_samples = 0

    with open(OUTPUT_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(columns)

        for gesture, label in LABEL_MAP.items():
            total_samples += process_gesture(gesture, label, writer)

    print("\n========== DATASET SUMMARY ==========")
    print(f"Total samples: {total_samples}")
    print("Features per sample: 42")
    print(f"Classes: {len(LABEL_MAP)}")
    print(f"Output: {OUTPUT_PATH}")
    print("=====================================")


if __name__ == "__main__":
    main()
