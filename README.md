# CV Experiments

Personal computer vision playground. Shared venv at root.

## Setup (once)

```bash
python3 -m venv venv
source venv/bin/activate
pip install opencv-python mediapipe deepface numpy
```

---

## Projects

### 1. face-tracker
Real-time face detection + multi-face tracking with optional identity recognition.

```bash
source venv/bin/activate && python3 face-tracker/main.py
```

| Key | Action |
|-----|--------|
| `r` | Register the largest face (prompts for name) |
| `c` | Clear all tracks |
| `q` | Quit |

---

### 2. finger-draw
Draw on the camera feed in real-time using your index finger.

```bash
source venv/bin/activate && python3 finger-draw/main.py
```

| Gesture | Action |
|---------|--------|
| Index finger up | Draw |
| Index + middle up | Erase |
| Fist / all down | Pause (lift pen) |
| Hover finger in top bar | Pick color |

| Key | Action |
|-----|--------|
| `c` | Clear canvas |
| `q` | Quit |
