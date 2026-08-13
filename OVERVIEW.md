# Project Overview

A personal computer vision playground built in Python, running entirely on a laptop webcam. Two separate experiments live in the same repo and share a single virtual environment.

---

## Tech Stack

| Layer | Tool | Purpose |
|---|---|---|
| Language | Python 3.11 | Core runtime |
| Camera I/O + display | OpenCV (`opencv-python` 5.x) | Capture frames, draw overlays, show window |
| Hand tracking | MediaPipe 1.0 Tasks API | 21-point hand landmark detection |
| Face landmark detection | MediaPipe 1.0 Tasks API | 478-point face mesh for eye tracking |
| Face detection | OpenCV Haar Cascade | Frontal face bounding boxes |
| Face recognition | DeepFace + Facenet | 128-d face embeddings for identity matching |
| Numerical computation | NumPy | Vector math, canvas operations, distance calculations |

---

## Project 1 — Face Tracker (`face-tracker/`)

Detects and tracks multiple faces in real time from the laptop camera, and can optionally recognize registered individuals.

### How it works

1. Each frame is passed through OpenCV's Haar Cascade detector to get face bounding boxes.
2. A **centroid tracker** matches each new detection to an existing tracked face by finding the closest centroid. If no match is found within a distance threshold, a new track ID is assigned. Tracks that disappear for more than N frames are dropped.
3. Every 5 frames, DeepFace extracts a 128-dimensional embedding for each tracked face using the **Facenet** model. The embedding is compared against any saved known faces using cosine distance.
4. Each face gets a persistent colored bounding box and label (`name #id` or `Unknown #id`) that stays consistent across frames.

### Features

- Multi-face tracking with stable IDs across frames
- Per-track color coding that survives re-detection
- Identity recognition — register your face with a name, saved to disk, persists across restarts
- FPS counter and live face count overlay
- Press `r` to register the largest face on screen, `c` to clear all tracks, `q` to quit

### Files

```
face-tracker/
├── main.py          — camera loop, overlay rendering, key controls
├── tracker.py       — centroid tracker class
├── recognizer.py    — DeepFace embedding extraction and identity matching
└── requirements.txt
```

---

## Project 2 — Finger Draw (`finger-draw/`)

An augmented reality drawing canvas — you draw directly on the live camera feed using your index finger, with no physical contact required.

### How it works

1. MediaPipe's **Hand Landmarker** model detects 21 3D keypoints on the hand each frame.
2. A finger is considered "up" when its tip landmark is above its middle joint (lower Y value in image coordinates).
3. When the index finger is up, the tip position is tracked and a line is drawn on an invisible canvas layer. The canvas is blended on top of the camera frame each frame.
4. A separate **Face Landmarker** model runs simultaneously, detecting 478 face landmarks including detailed eye contours.
5. The **Eye Aspect Ratio (EAR)** is calculated each frame for both eyes: `EAR = (vertical distances) / (2 × horizontal distance)`. When EAR drops below a threshold the eye is considered shut; when it rises back up, a blink is registered.
6. Three blinks within a 4-second window clears the canvas.

### Features

- Real-time drawing on the camera feed with index finger
- 7-color palette at the top of the screen — hover your finger over it to switch colors
- Blink 3 times to clear the canvas (EAR-based detection, not timer-gated)
- Live blink counter (3 dots bottom-left) shows progress toward the clear
- "CLEARED!" flash animation on wipe
- FPS and mode status overlay (Drawing / Picking color / Idle)
- Press `q` to quit

### Files

```
finger-draw/
├── main.py              — camera loop, drawing logic, canvas blending, UI
├── hands.py             — MediaPipe Hand Landmarker wrapper
├── blink_detector.py    — MediaPipe Face Landmarker + EAR blink counting
├── hand_landmarker.task — MediaPipe hand model (not in git)
└── face_landmarker.task — MediaPipe face model (not in git)
```

---

## Repo Structure

```
face-tracking-app/
├── venv/              — shared Python virtual environment (not in git)
├── face-tracker/      — Project 1
├── finger-draw/       — Project 2
├── README.md          — quick-start and controls reference
└── OVERVIEW.md        — this file
```
