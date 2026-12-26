import time
from collections import Counter, deque
from pathlib import Path

import cv2
import mediapipe as mp
import requests

from preprocess import GESTURE_ACTIONS, draw_landmarks

API_BASE_URL = "http://127.0.0.1:8000"
BASE_DIR = Path(__file__).parent
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"

CONFIDENCE_THRESHOLD = 0.80
WINDOW_SIZE = 7
COOLDOWN = 1.8
SWIPE_WINDOW = 12
SWIPE_THRESHOLD = 0.18
DRY_RUN = False
API_INTERVAL = 0.10


def get_stable_prediction(predictions):
    if len(predictions) < WINDOW_SIZE:
        return None
    valid_predictions = [p for p in predictions if p is not None]
    if not valid_predictions:
        return None
    gesture, count = Counter(valid_predictions).most_common(1)[0]
    return gesture if count >= 4 else None


def send_control(gesture):
    action = GESTURE_ACTIONS.get(gesture)
    if DRY_RUN:
        print(f"\n[DRY RUN] Would execute: {gesture} ({action})")
        return True, None

    try:
        response = requests.post(
            f"{API_BASE_URL}/control",
            json={"gesture": gesture, "action": action},
            timeout=5,
        )
        response.raise_for_status()
        result = response.json()
        print("\nSpotify action:", result.get("message", result.get("status")))
        return True, result.get("current_track")
    except requests.RequestException as error:
        print("\nSpotify control request failed:", error)
        if getattr(error, "response", None) is not None:
            print("Server response:", error.response.text)
        return False, None


def main():
    if not HAND_MODEL_PATH.exists():
        raise FileNotFoundError("Hand Landmarker model not found!")

    predictions = deque(maxlen=WINDOW_SIZE)
    wrist_positions = deque(maxlen=SWIPE_WINDOW)

    last_action_time = 0.0
    last_emitted_gesture = None
    last_confidence = None
    stable_gesture = None
    last_api_request = 0.0
    last_timestamp_ms = -1
    current_track_label = ""

    print("GestureGroove Desktop Client started!")
    print("API:", API_BASE_URL)
    print("Dry run:", DRY_RUN)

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

    print("\nPress Q to quit.")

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
                current_status = "Waiting for hand..."

                if result.hand_landmarks:
                    landmarks = result.hand_landmarks[0]
                    draw_landmarks(frame, landmarks)
                    current_time = time.monotonic()

                    if current_time - last_api_request >= API_INTERVAL:
                        last_api_request = current_time
                        payload = {
                            "landmarks": [
                                {"x": float(point.x), "y": float(point.y)}
                                for point in landmarks
                            ]
                        }

                        try:
                            response = requests.post(
                                f"{API_BASE_URL}/predict",
                                json=payload,
                                timeout=2,
                            )
                            response.raise_for_status()
                            data = response.json()

                            gesture = data["gesture"]
                            confidence = float(data["confidence"])
                            accepted = data["accepted"]
                            last_confidence = confidence

                            if accepted and confidence >= CONFIDENCE_THRESHOLD:
                                predictions.append(gesture)
                            else:
                                predictions.append(None)

                            stable_gesture = get_stable_prediction(predictions)
                            wrist_positions.append(landmarks[0].x)
                        except requests.RequestException as error:
                            print("\nPrediction API error:", error)
                            predictions.append(None)
                            stable_gesture = None

                    swipe_detected = False
                    if len(wrist_positions) == SWIPE_WINDOW:
                        displacement = wrist_positions[-1] - wrist_positions[0]
                        if (
                            displacement < -SWIPE_THRESHOLD
                            and time.monotonic() - last_action_time >= COOLDOWN
                        ):
                            print("\nSWIPE LEFT DETECTED!")
                            ok, track = send_control("swipe_left")
                            if ok:
                                last_action_time = time.monotonic()
                                if track and track.get("name"):
                                    artists = ", ".join(track.get("artists", []))
                                    current_track_label = f"{track['name']} - {artists}"

                            wrist_positions.clear()
                            predictions.clear()
                            stable_gesture = None
                            last_emitted_gesture = None
                            swipe_detected = True

                    if not swipe_detected and stable_gesture is not None:
                        if stable_gesture == "neutral":
                            last_emitted_gesture = None
                        elif (
                            stable_gesture != last_emitted_gesture
                            and time.monotonic() - last_action_time >= COOLDOWN
                        ):
                            print(f"\nGESTURE DETECTED: {stable_gesture}")
                            ok, track = send_control(stable_gesture)
                            if ok:
                                last_action_time = time.monotonic()
                                last_emitted_gesture = stable_gesture
                                if track and track.get("name"):
                                    artists = ", ".join(track.get("artists", []))
                                    current_track_label = f"{track['name']} - {artists}"

                    current_status = (
                        f"Gesture: {stable_gesture}"
                        if stable_gesture is not None
                        else "Gesture: Stabilizing..."
                    )
                else:
                    predictions.clear()
                    wrist_positions.clear()
                    stable_gesture = None
                    last_confidence = None
                    last_emitted_gesture = None
                    current_status = "No Hand Detected"

                cv2.putText(frame, current_status, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                if last_confidence is not None:
                    cv2.putText(frame, f"Confidence: {last_confidence:.2f}", (10, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                mode_text = "DRY RUN" if DRY_RUN else "SPOTIFY CONTROL ON"
                cv2.putText(frame, mode_text, (10, 110), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)

                if current_track_label:
                    cv2.putText(frame, f"Now Playing: {current_track_label[:42]}", (10, 145), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (120, 255, 160), 2)

                cv2.putText(frame, "Press Q to quit", (10, frame.shape[0] - 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                cv2.imshow("GestureGroove - Spotify Control", frame)
                if (cv2.waitKey(1) & 0xFF) == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print("\nGestureGroove stopped.")


if __name__ == "__main__":
    main()
