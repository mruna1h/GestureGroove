import csv
import time
from pathlib import Path

import cv2
import mediapipe as mp

from preprocess import LABELS, draw_landmarks, normalize_landmarks

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"
DATASET_PATH = Path(__file__).parent / "data" / "gestures.csv"
MAX_SAMPLES = 300


def create_csv():
    DATASET_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not DATASET_PATH.exists() or DATASET_PATH.stat().st_size == 0:
        columns = []
        for i in range(21):
            columns.append(f"x{i}")
            columns.append(f"y{i}")
        columns.append("label")

        with open(DATASET_PATH, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(columns)


def load_counts():
    counts = {i: 0 for i in LABELS}

    with open(DATASET_PATH, "r", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            label = int(row["label"])
            if label in counts:
                counts[label] += 1

    return counts


def save_sample(features, label):
    with open(DATASET_PATH, "a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(features + [label])


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("Hand Landmarker model not found!")

    create_csv()
    counts = load_counts()

    print("\nCurrent dataset counts:")
    for label, name in LABELS.items():
        print(f"  {label}: {name} -> {counts[label]}/{MAX_SAMPLES}")

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam!")

    print("\nDataset collection started!")
    print("Press keys 0-4 to save one sample.")
    print("Press Q to quit.")

    last_timestamp_ms = -1

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    print("Failed to read frame.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(last_timestamp_ms + 1, time.monotonic_ns() // 1_000_000)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)

                landmarks = None
                features = None

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_landmarks(frame, landmarks)
                    features = normalize_landmarks(landmarks)
                    cv2.putText(frame, "Hand Detected", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "No Hand Detected", (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

                y_position = 75
                for label, name in LABELS.items():
                    text = f"{label}: {name} - {counts[label]}/{MAX_SAMPLES}"
                    cv2.putText(frame, text, (10, y_position), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                    y_position += 30

                cv2.putText(
                    frame,
                    "Press 0-4 to collect | Q to quit",
                    (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.55,
                    (255, 255, 0),
                    2,
                )

                cv2.imshow("GestureGroove - Data Collection", frame)
                key = cv2.waitKey(1) & 0xFF

                if key in [ord(str(i)) for i in LABELS]:
                    label = int(chr(key))
                    if features is None:
                        print("No valid hand detected. Sample not saved.")
                    elif counts[label] >= MAX_SAMPLES:
                        print(f"{LABELS[label]} already has {MAX_SAMPLES} samples.")
                    else:
                        save_sample(features, label)
                        counts[label] += 1
                        print(f"Saved {LABELS[label]}: {counts[label]}/{MAX_SAMPLES}")

                if key == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

        print("\nDataset collection ended.")
        for label, name in LABELS.items():
            print(f"  {name}: {counts[label]} samples")
        print(f"\nDataset saved at: {DATASET_PATH}")


if __name__ == "__main__":
    main()
