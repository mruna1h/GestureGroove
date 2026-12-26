# GestureGroove — AI Gesture-Controlled Spotify

Control Spotify playback hands-free using webcam hand gestures detected by **MediaPipe HandLandmarker**, classified with a **custom scikit-learn ML model**, and connected to the **Spotify Web API** via OAuth 2.0.

## Gesture Mappings

| Gesture | Type | Spotify Action |
| :--- | :--- | :--- |
| **Open Palm** (`open_palm`) | Static ML class | Play / Pause |
| **Thumbs Up** (`thumbs_up`) | Static ML class | Like Currently Playing Track (`PUT /me/library`) |
| **Two Fingers** (`two_fingers`) | Static ML class | Next Track |
| **Swipe Left** (`swipe_left`) | Motion (wrist displacement) | Previous Track |
| **Pinch** (`pinch`) | Static ML class | Mute / Unmute (where device supports volume) |
| **Neutral** (`neutral`) | Static ML class | Idle / Reset trigger lock |

## Quick Start

1. **Install dependencies** (if not already installed in your virtual environment):
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure Spotify credentials**:
   - In the Spotify Developer Dashboard, set your app's Redirect URI to `http://127.0.0.1:8000/callback`.
   - Copy `.env.example` to `.env` and fill in `SPOTIFY_CLIENT_ID` and `SPOTIFY_CLIENT_SECRET`.
   - Spotify Premium and an active Spotify client (Desktop app, Web Player, or phone) are required for playback control.

3. **Run the GestureGroove Web App**:
   ```bash
   uvicorn main:app --host 127.0.0.1 --port 8000
   ```

4. **Open in your browser**:
   - Visit `http://127.0.0.1:8000`
   - Click **Connect Spotify** to authorize via OAuth 2.0
   - Open Spotify and play any song on an active device
   - Click **Start Camera** and control your music with hand gestures (or toggle **Spotify Control** off for Dry Run testing)
   - Visit `http://127.0.0.1:8000/docs` for interactive Swagger API docs

5. **Optional Desktop OpenCV Mode** (while `uvicorn` is running):
   ```bash
   python realtime_spotify.py
   ```

## Collecting Your Own Data & Retraining

```bash
python collect_data.py
python train_model.py --dataset data/gestures.csv
```

## API Endpoints

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/` | `GET` | Serves the GestureGroove web application |
| `/login` | `GET` | Starts Spotify OAuth 2.0 Authorization Code flow |
| `/callback` | `GET` | Handles Spotify OAuth callback & caches tokens |
| `/detect` | `POST` | Runs backend MediaPipe HandLandmarker on a webcam frame and returns 21 landmarks |
| `/predict` | `POST` | Accepts 21 hand landmarks → `{gesture, confidence, accepted, metadata}` |
| `/control` | `POST` | Accepts `{gesture, action}` → `{status, gesture, action, message, current_track}` |
| `/spotify/current-track` | `GET` | Returns currently playing Spotify track and active device info |
| `/spotify/devices` | `GET` | Lists available Spotify Connect devices |
