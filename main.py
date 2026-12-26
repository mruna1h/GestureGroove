import base64
import json
import math
import os
import secrets
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlencode

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Response
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from preprocess import GESTURE_ACTIONS, normalize_landmarks

load_dotenv()

BASE_DIR = Path(__file__).parent
FRONTEND_DIR = BASE_DIR / "frontend"
MODEL_PATH = BASE_DIR / "models" / "gesture_classifier.joblib"
HAND_MODEL_PATH = BASE_DIR / "models" / "hand_landmarker.task"
TOKEN_CACHE_PATH = BASE_DIR / ".spotify_token.json"

CLIENT_ID = os.getenv("SPOTIFY_CLIENT_ID")
CLIENT_SECRET = os.getenv("SPOTIFY_CLIENT_SECRET")
REDIRECT_URI = os.getenv("SPOTIFY_REDIRECT_URI", "http://127.0.0.1:8000/callback")

SCOPES = (
    "user-modify-playback-state "
    "user-read-playback-state "
    "user-read-currently-playing "
    "user-library-modify"
)

AUTH_URL = "https://accounts.spotify.com/authorize"
TOKEN_URL = "https://accounts.spotify.com/api/token"
API_URL = "https://api.spotify.com/v1"

CONFIDENCE_THRESHOLD = 0.80

if not MODEL_PATH.exists():
    raise FileNotFoundError(f"Trained classifier not found at {MODEL_PATH}")

saved_data = joblib.load(MODEL_PATH)
model = saved_data["model"]
LABEL_NAMES = saved_data["label_names"]
FEATURE_COLUMNS = saved_data["feature_columns"]
MODEL_NAME = saved_data.get("model_name", type(model).__name__)

oauth_states: set[str] = set()
token_data: dict = {}
muted_volumes: dict[str, int] = {}

_landmarker_lock = threading.Lock()
_hand_landmarker = None
_last_timestamp_ms = -1


def load_cached_tokens() -> None:
    if TOKEN_CACHE_PATH.exists():
        try:
            cached = json.loads(TOKEN_CACHE_PATH.read_text(encoding="utf-8"))
            if isinstance(cached, dict) and cached.get("refresh_token"):
                token_data.update(cached)
        except (OSError, json.JSONDecodeError):
            pass


def save_cached_tokens() -> None:
    try:
        TOKEN_CACHE_PATH.write_text(json.dumps(token_data, indent=2), encoding="utf-8")
    except OSError:
        pass


def clear_cached_tokens() -> None:
    token_data.clear()
    muted_volumes.clear()
    if TOKEN_CACHE_PATH.exists():
        try:
            TOKEN_CACHE_PATH.unlink()
        except OSError:
            pass


def get_hand_landmarker():
    """Lazily initialize the MediaPipe HandLandmarker (caller must hold _landmarker_lock)."""
    global _hand_landmarker
    if _hand_landmarker is None:
        if not HAND_MODEL_PATH.exists():
            raise HTTPException(
                status_code=500,
                detail=f"Hand landmarker model not found at {HAND_MODEL_PATH}",
            )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(HAND_MODEL_PATH)),
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=1,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.45,
            min_tracking_confidence=0.35,
        )
        _hand_landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
    return _hand_landmarker


@asynccontextmanager
async def lifespan(_app: FastAPI):
    load_cached_tokens()
    yield
    global _hand_landmarker
    with _landmarker_lock:
        if _hand_landmarker is not None:
            _hand_landmarker.close()
            _hand_landmarker = None


app = FastAPI(
    title="GestureGroove API",
    description="AI Gesture-Controlled Spotify Player (MediaPipe + Custom ML)",
    version="1.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if FRONTEND_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(FRONTEND_DIR)), name="static")


# ---------------------------------------------------------------------------
# Pydantic Schemas
# ---------------------------------------------------------------------------


class Landmark(BaseModel):
    x: float
    y: float
    z: float | None = None


class DetectRequest(BaseModel):
    image: str


class PredictRequest(BaseModel):
    landmarks: list[Landmark]


class ControlRequest(BaseModel):
    gesture: str
    action: str | None = None
    device_id: str | None = None


class TransferRequest(BaseModel):
    device_id: str
    play: bool = False


# ---------------------------------------------------------------------------
# Spotify Auth, Profile & API Helpers
# ---------------------------------------------------------------------------


def check_credentials() -> None:
    if not CLIENT_ID or not CLIENT_SECRET:
        raise HTTPException(
            status_code=500,
            detail="Spotify credentials (SPOTIFY_CLIENT_ID / SPOTIFY_CLIENT_SECRET) are missing from .env",
        )


def get_access_token() -> str:
    if not token_data:
        raise HTTPException(
            status_code=401,
            detail="Please connect Spotify first using /login",
        )

    if time.time() >= token_data.get("expires_at", 0) - 60:
        check_credentials()
        response = requests.post(
            TOKEN_URL,
            data={
                "grant_type": "refresh_token",
                "refresh_token": token_data["refresh_token"],
            },
            auth=(CLIENT_ID, CLIENT_SECRET),
            timeout=20,
        )

        if not response.ok:
            clear_cached_tokens()
            raise HTTPException(
                status_code=401,
                detail="Spotify token refresh failed. Please login again.",
            )

        data = response.json()
        token_data["access_token"] = data["access_token"]
        if "refresh_token" in data:
            token_data["refresh_token"] = data["refresh_token"]
        token_data["expires_at"] = time.time() + data["expires_in"]
        save_cached_tokens()

    return token_data["access_token"]


def spotify_request(method: str, endpoint: str, params=None, json_body=None) -> dict:
    access_token = get_access_token()
    url = f"{API_URL}{endpoint}"

    try:
        response = requests.request(
            method=method,
            url=url,
            headers={"Authorization": f"Bearer {access_token}"},
            params=params,
            json=json_body,
            timeout=20,
        )
    except requests.RequestException as error:
        raise HTTPException(
            status_code=502,
            detail=f"Spotify connection error: {error}",
        )

    if not response.ok:
        try:
            error_details = response.json()
        except ValueError:
            error_details = response.text

        if isinstance(error_details, dict) and isinstance(error_details.get("error"), dict):
            msg = error_details["error"].get("message", "Spotify API error")
            reason = error_details["error"].get("reason")
            detail = f"{msg} ({reason})" if reason else msg
        else:
            detail = error_details

        raise HTTPException(status_code=response.status_code, detail=detail)

    if response.status_code == 204 or not response.content or not response.content.strip():
        return {}

    try:
        return response.json()
    except requests.exceptions.JSONDecodeError:
        return {}


def fetch_user_profile_safe(force_refresh: bool = False) -> dict | None:
    """Fetch and cache the connected Spotify user's display name and avatar via GET /v1/me."""
    if not token_data:
        return None
    if not force_refresh and isinstance(token_data.get("user"), dict):
        return token_data["user"]

    try:
        me = spotify_request("GET", "/me")
        if not isinstance(me, dict) or not me.get("id"):
            return None
        images = me.get("images") or []
        profile = {
            "id": me.get("id"),
            "display_name": me.get("display_name") or me.get("id"),
            "avatar": images[0].get("url") if images else None,
            "profile_url": (me.get("external_urls") or {}).get("spotify"),
        }
        token_data["user"] = profile
        save_cached_tokens()
        return profile
    except HTTPException:
        return token_data.get("user")


def fetch_devices_safe() -> list[dict]:
    if not token_data:
        return []
    try:
        data = spotify_request("GET", "/me/player/devices")
        devices = data.get("devices", []) if isinstance(data, dict) else []
        return [
            {
                "id": d.get("id"),
                "name": d.get("name", "Spotify Device"),
                "type": d.get("type", "Unknown"),
                "is_active": bool(d.get("is_active", False)),
                "is_restricted": bool(d.get("is_restricted", False)),
                "supports_volume": bool(d.get("supports_volume", False)),
                "volume_percent": d.get("volume_percent"),
            }
            for d in devices
            if d.get("id")
        ]
    except HTTPException:
        return []


def resolve_target_device_id(requested_device_id: str | None = None) -> str | None:
    """Use requested device_id, otherwise active device, otherwise first available non-restricted device."""
    if requested_device_id:
        return requested_device_id
    devices = fetch_devices_safe()
    active = next((d for d in devices if d["is_active"] and not d["is_restricted"]), None)
    if active:
        return active["id"]
    fallback = next((d for d in devices if not d["is_restricted"]), None)
    return fallback["id"] if fallback else None


def format_track_payload(playback: dict | None) -> dict | None:
    """Extract a clean, frontend-friendly current_track dictionary from Spotify playback JSON."""
    if not playback or not isinstance(playback, dict):
        return None

    item = playback.get("item")
    device = playback.get("device") or {}

    if not item:
        return None

    album = item.get("album") or item.get("show") or {}
    images = album.get("images") or item.get("images") or []
    album_art = images[0].get("url") if images else None
    artists = [a.get("name", "") for a in item.get("artists", []) if a.get("name")]
    if not artists and isinstance(item.get("show"), dict) and item["show"].get("publisher"):
        artists = [item["show"]["publisher"]]
    device_id = device.get("id")

    return {
        "name": item.get("name", "Unknown Track"),
        "artists": artists,
        "album": album.get("name", ""),
        "album_art": album_art,
        "uri": item.get("uri"),
        "is_playing": bool(playback.get("is_playing", False)),
        "progress_ms": playback.get("progress_ms", 0) or 0,
        "duration_ms": item.get("duration_ms", 0) or 0,
        "external_url": (item.get("external_urls") or {}).get("spotify"),
        "device_id": device_id,
        "device_name": device.get("name"),
        "device_type": device.get("type"),
        "volume_percent": device.get("volume_percent"),
        "supports_volume": bool(device.get("supports_volume", False)),
        "is_muted": bool(device_id and device_id in muted_volumes)
        or device.get("volume_percent") == 0,
    }


def fetch_current_track_safe() -> tuple[dict | None, dict | None]:
    """Fetch current playback state safely without raising if Spotify is idle."""
    if not token_data:
        return None, None
    try:
        playback = spotify_request("GET", "/me/player")
        if not playback:
            return None, None
        return format_track_payload(playback), playback.get("device")
    except HTTPException:
        return None, None


# ---------------------------------------------------------------------------
# Web Frontend & Health Routes
# ---------------------------------------------------------------------------


@app.get("/")
def home():
    index_path = FRONTEND_DIR / "index.html"
    if index_path.exists():
        return FileResponse(
            index_path,
            headers={
                "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
                "Pragma": "no-cache",
            },
        )
    return {
        "message": "GestureGroove API is running!",
        "docs": "/docs",
    }


@app.get("/api/health")
def health():
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "spotify_connected": bool(token_data.get("access_token")),
        "credentials_configured": bool(CLIENT_ID and CLIENT_SECRET),
    }


# ---------------------------------------------------------------------------
# Spotify OAuth & Playback State Routes
# ---------------------------------------------------------------------------


@app.get("/login")
def login(show_dialog: bool = True):
    """Start Spotify OAuth 2.0 flow. show_dialog=True always displays Spotify's approval/account switcher."""
    check_credentials()
    state = secrets.token_urlsafe(32)
    oauth_states.add(state)

    params = {
        "client_id": CLIENT_ID,
        "response_type": "code",
        "redirect_uri": REDIRECT_URI,
        "scope": SCOPES,
        "state": state,
        "show_dialog": "true" if show_dialog else "false",
    }
    return RedirectResponse(f"{AUTH_URL}?{urlencode(params)}")


@app.get("/callback")
def callback(
    code: str | None = None,
    state: str | None = None,
    error: str | None = None,
):
    if not state or state not in oauth_states:
        raise HTTPException(status_code=400, detail="Invalid OAuth state")

    oauth_states.remove(state)

    if error:
        return RedirectResponse(f"/?{urlencode({'error': error})}")

    if not code:
        raise HTTPException(status_code=400, detail="Authorization code missing")

    check_credentials()

    response = requests.post(
        TOKEN_URL,
        data={
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": REDIRECT_URI,
        },
        auth=(CLIENT_ID, CLIENT_SECRET),
        timeout=20,
    )

    if not response.ok:
        raise HTTPException(status_code=502, detail="Spotify token exchange failed")

    data = response.json()
    token_data.clear()
    token_data["access_token"] = data["access_token"]
    token_data["refresh_token"] = data["refresh_token"]
    token_data["expires_at"] = time.time() + data["expires_in"]
    save_cached_tokens()

    # Fetch connected Spotify account name & avatar right away
    fetch_user_profile_safe(force_refresh=True)

    if (FRONTEND_DIR / "index.html").exists():
        return RedirectResponse("/?connected=1")

    return HTMLResponse(
        "<h2>Spotify connected successfully!</h2><p>You can return to GestureGroove.</p>"
    )


@app.post("/logout")
def logout():
    clear_cached_tokens()
    return {"status": "disconnected"}


@app.get("/spotify/status")
def spotify_status(response: Response):
    response.headers["Cache-Control"] = "no-store"
    connected = bool(token_data.get("access_token"))
    user = fetch_user_profile_safe() if connected else None
    return {
        "connected": connected,
        "user": user,
        "credentials_configured": bool(CLIENT_ID and CLIENT_SECRET),
        "model_name": MODEL_NAME,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "gesture_actions": GESTURE_ACTIONS,
    }


@app.get("/spotify/devices")
def get_devices(response: Response):
    response.headers["Cache-Control"] = "no-store"
    return spotify_request("GET", "/me/player/devices")


@app.post("/spotify/transfer")
def transfer_playback(request: TransferRequest):
    """Transfer Spotify playback focus to a chosen device from /spotify/devices."""
    spotify_request(
        "PUT",
        "/me/player",
        json_body={"device_ids": [request.device_id], "play": request.play},
    )
    time.sleep(0.25)
    current_track, _ = fetch_current_track_safe()
    return {
        "status": "success",
        "device_id": request.device_id,
        "current_track": current_track,
        "devices": fetch_devices_safe(),
    }


@app.get("/spotify/current-track")
def get_current_track(response: Response):
    response.headers["Cache-Control"] = "no-store"
    if not token_data:
        return {
            "connected": False,
            "user": None,
            "current_track": None,
            "device": None,
            "devices": [],
            "error": None,
        }

    user = fetch_user_profile_safe()
    try:
        playback = spotify_request("GET", "/me/player")
    except HTTPException as exc:
        if exc.status_code == 401:
            return {
                "connected": False,
                "user": None,
                "current_track": None,
                "device": None,
                "devices": [],
                "error": "Session expired. Please reconnect Spotify.",
            }
        return {
            "connected": True,
            "user": user,
            "current_track": None,
            "device": None,
            "devices": fetch_devices_safe(),
            "error": str(exc.detail),
        }

    return {
        "connected": True,
        "user": user,
        "current_track": format_track_payload(playback),
        "device": playback.get("device") if isinstance(playback, dict) else None,
        "devices": fetch_devices_safe(),
        "error": None,
    }


# ---------------------------------------------------------------------------
# Vision & ML API Endpoints
# ---------------------------------------------------------------------------


@app.post("/detect")
def detect_hand(request: DetectRequest):
    """Extract 21 MediaPipe hand landmarks on the backend from a base64-encoded webcam frame."""
    global _last_timestamp_ms

    image_b64 = request.image.strip()
    if "," in image_b64:
        image_b64 = image_b64.split(",", 1)[1]

    try:
        raw_bytes = base64.b64decode(image_b64)
    except Exception:
        raise HTTPException(status_code=422, detail="Invalid base64 image payload.")

    np_buf = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame_bgr = cv2.imdecode(np_buf, cv2.IMREAD_COLOR)
    if frame_bgr is None:
        raise HTTPException(status_code=422, detail="Could not decode image frame.")

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

    t0 = time.perf_counter()
    with _landmarker_lock:
        landmarker = get_hand_landmarker()
        timestamp_ms = max(_last_timestamp_ms + 1, time.monotonic_ns() // 1_000_000)
        _last_timestamp_ms = timestamp_ms
        result = landmarker.detect_for_video(mp_image, timestamp_ms)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    if not result.hand_landmarks:
        return {
            "hand_detected": False,
            "landmarks": [],
            "inference_ms": round(elapsed_ms, 2),
        }

    hand = result.hand_landmarks[0]
    landmarks = [
        {"x": round(float(lm.x), 5), "y": round(float(lm.y), 5), "z": round(float(lm.z), 5)}
        for lm in hand
    ]

    return {
        "hand_detected": True,
        "landmarks": landmarks,
        "inference_ms": round(elapsed_ms, 2),
    }


def detect_geometric_pinch(landmarks: list[Landmark]) -> float | None:
    """
    Detect a true thumb-to-index pinch gesture (OK-pinch or closed pinch) using
    scale-invariant landmark distances normalized by palm length (wrist 0 -> middle MCP 9).
    Returns a confidence score in [0.85, 0.97] if pinched, otherwise None.
    """
    pts = np.array([(lm.x, lm.y) for lm in landmarks], dtype=np.float32)
    palm = float(np.linalg.norm(pts[9] - pts[0]))
    if palm < 1e-5:
        return None

    pinch_dist = float(np.linalg.norm(pts[4] - pts[8])) / palm
    index_reach = float(np.linalg.norm(pts[8] - pts[0])) / palm
    index_from_mcp = float(np.linalg.norm(pts[8] - pts[5])) / palm
    thumb_reach = float(np.linalg.norm(pts[4] - pts[0])) / palm

    if (
        pinch_dist < 0.34
        and index_reach > 1.05
        and index_from_mcp > 0.42
        and thumb_reach > 0.90
    ):
        # Tighter pinch -> higher confidence (0.85 at 0.34 up to 0.97 at <=0.10)
        closeness = max(0.0, min(1.0, (0.34 - pinch_dist) / 0.24))
        return round(0.85 + 0.12 * closeness, 4)

    return None


@app.post("/predict")
def predict(request: PredictRequest):
    """Classify 21 hand landmarks into a gesture with confidence and metadata."""
    landmarks = request.landmarks

    if len(landmarks) != 21:
        raise HTTPException(
            status_code=422,
            detail="Exactly 21 hand landmarks are required.",
        )

    if not all(
        math.isfinite(value)
        for point in landmarks
        for value in (point.x, point.y)
    ):
        raise HTTPException(
            status_code=422,
            detail="Landmarks must contain finite coordinates.",
        )

    features = normalize_landmarks(landmarks)
    if features is None:
        raise HTTPException(status_code=422, detail="Invalid landmarks.")

    model_input = pd.DataFrame([features], columns=FEATURE_COLUMNS)
    probabilities = model.predict_proba(model_input)[0]

    best_index = int(probabilities.argmax())
    predicted_label = int(model.classes_[best_index])
    confidence = float(probabilities[best_index])
    gesture = LABEL_NAMES[predicted_label]

    class_probs = {
        LABEL_NAMES[int(cls)]: round(float(prob), 4)
        for cls, prob in zip(model.classes_, probabilities)
    }

    # Geometric pinch assist:
    # HaGRID's "thumb_index" class is an L-shape, not thumb-to-index contact.
    # Detect a true pinch (thumb tip 4 touching index tip 8 away from the palm)
    # without false-triggering on open palm, thumbs up, two fingers, or a closed fist.
    detector_source = MODEL_NAME
    pinch_conf = detect_geometric_pinch(landmarks)
    if pinch_conf is not None:
        gesture = "pinch"
        confidence = pinch_conf
        detector_source = f"{MODEL_NAME} + geometric_pinch"
        remaining = max(0.0, 1.0 - pinch_conf)
        other_sum = sum(v for k, v in class_probs.items() if k != "pinch")
        for k in list(class_probs.keys()):
            if k == "pinch":
                class_probs[k] = round(pinch_conf, 4)
            elif other_sum > 1e-6:
                class_probs[k] = round((class_probs[k] / other_sum) * remaining, 4)
            else:
                class_probs[k] = 0.0

    return {
        "gesture": gesture,
        "confidence": round(confidence, 4),
        "accepted": confidence >= CONFIDENCE_THRESHOLD,
        "metadata": {
            "landmarks": 21,
            "features": 42,
            "model": detector_source,
            "threshold": CONFIDENCE_THRESHOLD,
            "probabilities": class_probs,
        },
    }


@app.post("/control")
def control(request: ControlRequest):
    """Execute a Spotify playback command mapped from a gesture and return status + current_track."""
    gesture = request.gesture

    if gesture not in GESTURE_ACTIONS:
        raise HTTPException(status_code=400, detail="Unknown gesture.")

    action = GESTURE_ACTIONS[gesture]

    if request.action is not None and request.action != action:
        raise HTTPException(
            status_code=400,
            detail="Action does not match the supplied gesture.",
        )

    if action == "none":
        current_track, _ = fetch_current_track_safe()
        return {
            "status": "success",
            "gesture": gesture,
            "action": action,
            "message": "No Spotify action required.",
            "current_track": current_track,
        }

    target_device_id = resolve_target_device_id(request.device_id)
    device_params = {"device_id": target_device_id} if target_device_id else None

    if action == "play_pause":
        playback = spotify_request("GET", "/me/player")

        if playback and playback.get("is_playing"):
            spotify_request("PUT", "/me/player/pause", params=device_params)
            message = "Playback paused."
        else:
            if not playback and not target_device_id:
                raise HTTPException(
                    status_code=409,
                    detail="No Spotify player found. Open Spotify on your desktop, browser, or phone first.",
                )
            spotify_request("PUT", "/me/player/play", params=device_params)
            message = "Playback resumed."

    elif action == "like":
        current = spotify_request("GET", "/me/player/currently-playing")
        item = current.get("item")
        if not item or item.get("type") != "track":
            raise HTTPException(
                status_code=409,
                detail="No currently playing track found to like.",
            )

        spotify_request("PUT", "/me/library", params={"uris": item["uri"]})
        message = f"Liked '{item.get('name', 'track')}'."

    elif action == "next":
        if not target_device_id:
            raise HTTPException(
                status_code=409,
                detail="No active Spotify device found. Open Spotify and play a track first.",
            )
        spotify_request("POST", "/me/player/next", params=device_params)
        message = "Skipped to the next track."

    elif action == "previous":
        if not target_device_id:
            raise HTTPException(
                status_code=409,
                detail="No active Spotify device found. Open Spotify and play a track first.",
            )
        playback = None
        try:
            playback = spotify_request("GET", "/me/player")
        except HTTPException:
            playback = None

        spotify_request("POST", "/me/player/previous", params=device_params)
        # Spotify restarts the current track if progress_ms > ~3s; send a second call to jump back
        if isinstance(playback, dict) and (playback.get("progress_ms") or 0) > 3500:
            time.sleep(0.18)
            spotify_request("POST", "/me/player/previous", params=device_params)
        message = "Skipped to the previous track."

    elif action == "mute_unmute":
        devices = spotify_request("GET", "/me/player/devices")
        all_devices = devices.get("devices", [])
        device = next(
            (d for d in all_devices if d.get("id") == target_device_id and d.get("supports_volume")),
            None,
        ) or next(
            (d for d in all_devices if d.get("is_active") and d.get("supports_volume")),
            None,
        ) or next(
            (d for d in all_devices if d.get("supports_volume")),
            None,
        )

        if not device or not device.get("id"):
            raise HTTPException(
                status_code=409,
                detail="No active Spotify device supports remote volume control.",
            )

        device_id = device["id"]
        if device_id in muted_volumes:
            volume = muted_volumes.pop(device_id)
            spotify_request(
                "PUT",
                "/me/player/volume",
                params={"volume_percent": volume, "device_id": device_id},
            )
            message = f"Volume restored to {volume}%."
        else:
            current_volume = device.get("volume_percent")
            restore_volume = (
                current_volume
                if current_volume is not None and current_volume > 0
                else 50
            )
            muted_volumes[device_id] = restore_volume
            spotify_request(
                "PUT",
                "/me/player/volume",
                params={"volume_percent": 0, "device_id": device_id},
            )
            message = "Spotify muted."
    else:
        raise HTTPException(status_code=400, detail="Unsupported action.")

    if action in ("play_pause", "next", "previous", "mute_unmute"):
        time.sleep(0.25)

    current_track, _ = fetch_current_track_safe()

    return {
        "status": "success",
        "gesture": gesture,
        "action": action,
        "message": message,
        "current_track": current_track,
    }
