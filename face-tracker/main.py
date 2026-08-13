import cv2
import time
import numpy as np

from tracker import CentroidTracker
from recognizer import load_known_faces, save_face, get_encoding, identify

RECOG_EVERY_N = 5

face_cascade = cv2.CascadeClassifier(
    str(__import__("pathlib").Path(__file__).parent / "haarcascade_frontalface_default.xml")
)


def detect_faces(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(60, 60))
    return [(x, y, x + w, y + h) for (x, y, w, h) in faces] if len(faces) else []


def draw_overlay(frame, obj_id, bbox, label, color):
    x1, y1, x2, y2 = bbox
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
    tag = f"{label} #{obj_id}"
    (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
    cv2.putText(frame, tag, (x1 + 2, y1 - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)


def main():
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        raise RuntimeError("Cannot open camera — check permissions.")

    tracker = CentroidTracker(max_disappeared=30)
    known_faces = load_known_faces()
    labels = {}
    colors = {}
    frame_n = 0
    prev_time = time.time()

    print("Controls: [q] quit  [r] register face  [c] clear tracks")
    print(f"Loaded {len(known_faces)} known face(s): {list(known_faces.keys()) or 'none'}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        h, w = frame.shape[:2]
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        tracks = tracker.update(detect_faces(frame))

        for oid in tracks:
            if oid not in colors:
                rng = np.random.default_rng(oid * 17 + 3)
                colors[oid] = tuple(int(c) for c in rng.integers(80, 220, 3))

        if frame_n % RECOG_EVERY_N == 0:
            for oid, (_, bbox) in tracks.items():
                enc = get_encoding(rgb, bbox)
                labels[oid] = identify(enc, known_faces) or "Unknown"

        for oid, (_, bbox) in tracks.items():
            draw_overlay(frame, oid, bbox, labels.get(oid, "Unknown"), colors.get(oid, (0, 200, 0)))

        now = time.time()
        fps = 1.0 / (now - prev_time + 1e-9)
        prev_time = now

        cv2.putText(frame, f"FPS: {fps:.1f}  Faces: {len(tracks)}",
                    (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)
        cv2.putText(frame, "[q]quit  [r]register  [c]clear",
                    (10, h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

        cv2.imshow("Face Tracker", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            break
        elif key == ord("r"):
            if tracks:
                biggest = max(tracks.items(),
                              key=lambda kv: (kv[1][1][2] - kv[1][1][0]) * (kv[1][1][3] - kv[1][1][1]))
                oid, (_, bbox) = biggest
                enc = get_encoding(rgb, bbox)
                if enc is not None:
                    cv2.destroyAllWindows()
                    name = input("Enter name for this face: ").strip()
                    if name:
                        save_face(name, enc)
                        known_faces = load_known_faces()
                        labels[oid] = name
                        print(f"Saved '{name}'.")
                else:
                    print("Could not extract embedding — face too small or blurry.")
        elif key == ord("c"):
            tracker = CentroidTracker(max_disappeared=30)
            labels.clear()
            colors.clear()

        frame_n += 1

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
