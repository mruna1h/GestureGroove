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

