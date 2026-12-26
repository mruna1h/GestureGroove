import time
from pathlib import Path

import cv2
import mediapipe as mp

from preprocess import LANDMARK_NAMES, draw_landmarks

MODEL_PATH = Path(__file__).parent / "models" / "hand_landmarker.task"


def print_landmarks(landmarks):
    print("\n========== HAND LANDMARKS ==========\n")
    for i, landmark in enumerate(landmarks):
        print(
            f"{i:2d} {LANDMARK_NAMES[i]:15s} "
            f"x={landmark.x:.4f} "
            f"y={landmark.y:.4f} "
            f"z={landmark.z:.4f}"
        )
    print("\n====================================\n")


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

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
        raise RuntimeError("Could not open webcam.")

    print("Webcam started!")
    print("Press P to print landmarks.")
    print("Press Q to quit.")

    last_timestamp_ms = -1

    try:
        with HandLandmarker.create_from_options(options) as landmarker:
            while True:
                success, frame = cap.read()
                if not success:
                    print("Failed to read webcam frame.")
                    break

                frame = cv2.flip(frame, 1)
                rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)

                timestamp_ms = max(last_timestamp_ms + 1, time.monotonic_ns() // 1_000_000)
                last_timestamp_ms = timestamp_ms

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                landmarks = None

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_landmarks(frame, landmarks)
                    cv2.putText(frame, "Hand Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
                else:
                    cv2.putText(frame, "No Hand Detected", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

                cv2.imshow("GestureGroove - Hand Tracking", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("p") and landmarks is not None:
                    print_landmarks(landmarks)
                elif key == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
