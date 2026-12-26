# GestureGroove — AI Gesture-Controlled Spotify

Control Spotify playback hands-free using webcam hand gestures detected by **MediaPipe HandLandmarker**, classified with a **custom scikit-learn ML model**, and connected to the **Spotify Web API** via OAuth 2.0.

## Gesture Mappings

| Gesture | Type | Spotify Action |
| :--- | :--- | :--- |
| **Open Palm**  | Static ML class | Play / Pause |
| **Thumbs Up**| Static ML class | Like Currently Playing Track  |
| **Two Fingers**| Static ML class | Next Track |
| **Swipe Left** | Motion  | Previous Track |
| **Pinch** | Static ML class | Mute / Unmute |
| **Neutral**  | Static ML class | Idle / Reset trigger lock |

