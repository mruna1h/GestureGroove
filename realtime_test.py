import time
from collections import Counter, deque
from pathlib import Path

import cv2
import joblib
import mediapipe as mp
import pandas as pd

from preprocess import draw_landmarks, normalize_landmarks

BASE_DIR = Path(__file__).parent
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
CLASSIFIER_PATH = BASE_DIR / "models" / "gesture_classifier.joblib"

CONFIDENCE_THRESHOLD = 0.80
WINDOW_SIZE = 7
COOLDOWN = 1.8
SWIPE_WINDOW = 12
SWIPE_THRESHOLD = 0.18


def get_stable_prediction(predictions):
    if len(predictions) < WINDOW_SIZE:
        return None
    valid_predictions = [p for p in predictions if p is not None]
    if not valid_predictions:
        return None
    gesture, count = Counter(valid_predictions).most_common(1)[0]
    return gesture if count >= 4 else None


def main():
    if not HAND_MODEL_PATH.exists():
        raise FileNotFoundError("Hand Landmarker model not found!")
    if not CLASSIFIER_PATH.exists():
        raise FileNotFoundError("Gesture classifier not found!")

    saved_data = joblib.load(CLASSIFIER_PATH)
    model = saved_data["model"]
    label_names = saved_data["label_names"]
    feature_columns = saved_data["feature_columns"]

    if not hasattr(model, "predict_proba"):
        raise RuntimeError("Classifier does not support predict_proba!")

    print("Loaded model:", saved_data["model_name"])

    predictions = deque(maxlen=WINDOW_SIZE)
    wrist_positions = deque(maxlen=SWIPE_WINDOW)
    last_action_time = 0.0
    last_emitted_gesture = None
    last_timestamp_ms = -1

    BaseOptions = mp.tasks.BaseOptions
    HandLandmarker = mp.tasks.vision.HandLandmarker
    HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
        running_mode=RunningMode.VIDEO,
        num_hands=1,
    )

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam!")

    print("\nReal-time gesture recognition started! Press Q to quit.")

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

                confidence = None
                stable_label = None
                swipe_detected = False

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_landmarks(frame, landmarks)
                    features = normalize_landmarks(landmarks)

                    if features is not None:
                        model_input = pd.DataFrame([features], columns=feature_columns)
                        probabilities = model.predict_proba(model_input)[0]
                        best_index = int(probabilities.argmax())
                        predicted_label = int(model.classes_[best_index])
                        confidence = float(probabilities[best_index])

                        if confidence >= CONFIDENCE_THRESHOLD:
                            predictions.append(predicted_label)
                        else:
                            predictions.append(None)

                        stable_label = get_stable_prediction(predictions)
                    else:
                        predictions.append(None)

                    wrist_positions.append(landmarks[0].x)

                    if len(wrist_positions) == SWIPE_WINDOW:
                        displacement = wrist_positions[-1] - wrist_positions[0]
                        current_time = time.monotonic()

                        if displacement < -SWIPE_THRESHOLD and current_time - last_action_time >= COOLDOWN:
                            print("\nSWIPE LEFT DETECTED!")
                            last_action_time = current_time
                            wrist_positions.clear()
                            predictions.clear()
                            last_emitted_gesture = None
                            swipe_detected = True

                    if not swipe_detected and stable_label is not None:
                        gesture_name = label_names[stable_label]
                        current_time = time.monotonic()

                        if gesture_name == "neutral":
                            last_emitted_gesture = None
                        elif gesture_name != last_emitted_gesture and current_time - last_action_time >= COOLDOWN:
                            print(f"\nGESTURE DETECTED: {gesture_name}")
                            last_action_time = current_time
                            last_emitted_gesture = gesture_name

                    if stable_label is not None:
                        display_text = f"Gesture: {label_names[stable_label]}"
                        text_color = (0, 255, 0)
                    else:
                        display_text = "Gesture: Stabilizing..."
                        text_color = (0, 255, 255)
                else:
                    predictions.clear()
                    wrist_positions.clear()
                    last_emitted_gesture = None
                    display_text = "No Hand Detected"
                    text_color = (0, 0, 255)

                cv2.putText(frame, display_text, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, text_color, 2)
                if confidence is not None:
                    cv2.putText(frame, f"Confidence: {confidence:.2f}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                cv2.putText(frame, "Press Q to quit", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.imshow("GestureGroove - Real Time Recognition", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nGesture recognition stopped.")


if __name__ == "__main__":
    main()
