# GestureGroove — AI Gesture-Controlled Spotify

Control Spotify playback hands-free using webcam hand gestures detected by **MediaPipe HandLandmarker**, classified with a **custom scikit-learn ML model**, and connected to the **Spotify Web API** via OAuth 2.0.

## Gesture Mappings

| Gesture | Spotify Action |
| :--- |:--- |
| **Open Palm**  | Play / Pause |
| **Thumbs Up**| Like Currently Playing Track  |
| **Two Fingers**| Next Track |
| **Swipe Left** | Previous Track |
| **Pinch** | Mute / Unmute |
| **Neutral**  | Idle / Reset trigger lock |

