# Face Tracking App — Implementation Plan


to run: source venv/bin/activate && python3 main.py

## Goal
Real-time face detection + tracking from laptop webcam, with optional identity recognition.

---

## Tech Stack
| Layer | Library | Why |
|---|---|---|
| Camera capture | `opencv-python` | Standard, cross-platform |
| Face detection | `mediapipe` | Fast, Apple Silicon native, no dlib compile needed |
| Face recognition | `face_recognition` | dlib-based, 128-d embeddings |
| Tracking | Custom centroid tracker | Simple, no extra deps |
| Display | OpenCV imshow | Inline with capture loop |

---

## Flow

```
Camera Frame
    │
    ▼
[MediaPipe] Detect face bounding boxes
    │
    ├─ No faces → display frame → next frame
    │
    ▼
[Centroid Tracker] Match detections to existing tracks (by IoU / distance)
    │
    ├─ New face (unmatched) → assign new Track ID
    │
    ▼
[face_recognition] Extract 128-d embedding (every N frames to save CPU)
    │
    ├─ Compare against known faces db (known_faces/)
    │
    ├─ Match found → label with name
    └─ No match → label as "Unknown #ID"
    │
    ▼
Overlay: bounding box + name + track ID + FPS
    │
    ▼
Display → wait for keypress:
    [q] quit
    [r] register current face with a name
    [c] clear all tracks
```

---

## File Structure
```
face-tracking-app/
├── PLAN.md              ← this file
├── main.py              ← entry point, camera loop
├── tracker.py           ← centroid tracker class
├── recognizer.py        ← face_recognition wrapper
├── known_faces/         ← stored face embeddings (created at runtime)
│   └── *.pkl
└── requirements.txt
```

---

## Implementation Steps

- [ ] 1. Write `requirements.txt`
- [ ] 2. Install dependencies into venv
- [ ] 3. Implement `tracker.py` — centroid tracker
- [ ] 4. Implement `recognizer.py` — load/save/match embeddings
- [ ] 5. Implement `main.py` — camera loop + overlay
- [ ] 6. Run and test on laptop camera

---

## Key Decisions
- **MediaPipe over Haar cascade**: better accuracy, faster on M-chip Macs
- **Every-N-frames recognition**: recognition is expensive (~30ms/face), so we run it every 5 frames and cache the label
- **Centroid tracking**: lightweight, no external tracker lib needed — matches faces by closest centroid distance between frames
- **known_faces/ as pkl**: embeddings saved to disk so registered faces survive restarts
