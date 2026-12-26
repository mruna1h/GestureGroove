"""Shared hand-landmark utilities used across collection, training, real-time scripts, and FastAPI."""

import math
from typing import Any, Sequence

NUM_LANDMARKS = 21

LANDMARK_NAMES = [
    "WRIST",
    "THUMB_CMC",
    "THUMB_MCP",
    "THUMB_IP",
    "THUMB_TIP",
    "INDEX_MCP",
    "INDEX_PIP",
    "INDEX_DIP",
    "INDEX_TIP",
    "MIDDLE_MCP",
    "MIDDLE_PIP",
    "MIDDLE_DIP",
    "MIDDLE_TIP",
    "RING_MCP",
    "RING_PIP",
    "RING_DIP",
    "RING_TIP",
    "PINKY_MCP",
    "PINKY_PIP",
    "PINKY_DIP",
    "PINKY_TIP",
]

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

LABELS = {
    0: "open_palm",
    1: "thumbs_up",
    2: "two_fingers",
    3: "pinch",
    4: "neutral",
}

GESTURE_ACTIONS = {
    "open_palm": "play_pause",
    "thumbs_up": "like",
    "two_fingers": "next",
    "pinch": "mute_unmute",
    "neutral": "none",
    "swipe_left": "previous",
}


def extract_xy_pairs(landmarks: Sequence[Any]) -> list[tuple[float, float]] | None:
    """Extract 21 finite (x, y) pairs from MediaPipe landmarks, dicts, or (x, y) sequences."""
    if len(landmarks) != NUM_LANDMARKS:
        return None

    coords: list[tuple[float, float]] = []
    for point in landmarks:
        try:
            if hasattr(point, "x") and hasattr(point, "y"):
                x = float(point.x)
                y = float(point.y)
            elif isinstance(point, dict):
                x = float(point["x"])
                y = float(point["y"])
            else:
                x = float(point[0])
                y = float(point[1])
        except (TypeError, ValueError, KeyError, IndexError):
            return None

        if not (math.isfinite(x) and math.isfinite(y)):
            return None
        coords.append((x, y))

    return coords


def normalize_landmarks(landmarks: Sequence[Any]) -> list[float] | None:
    """
    Convert 21 hand landmarks into a 42-feature translation- and scale-invariant vector:
      1. Subtract wrist (landmark 0) from every landmark.
      2. Divide all 42 coordinates by max absolute coordinate value.
    """
    coords = extract_xy_pairs(landmarks)
    if coords is None:
        return None

    wrist_x, wrist_y = coords[0]
    features: list[float] = []

    for x, y in coords:
        features.append(x - wrist_x)
        features.append(y - wrist_y)

    scale = max(abs(value) for value in features)
    if scale < 1e-6:
        return None

    return [value / scale for value in features]


def draw_landmarks(frame, landmarks) -> None:
    """Draw the 21-point hand skeleton on a BGR OpenCV frame."""
    import cv2

    height, width = frame.shape[:2]
    points = [(int(lm.x * width), int(lm.y * height)) for lm in landmarks]

    for start, end in HAND_CONNECTIONS:
        cv2.line(frame, points[start], points[end], (0, 230, 120), 2, cv2.LINE_AA)

    for idx, point in enumerate(points):
        color = (0, 140, 255) if idx == 0 else (0, 0, 255)
        cv2.circle(frame, point, 5, color, -1, cv2.LINE_AA)
