import pathlib
import time
import numpy as np
import mediapipe as mp

MODEL_PATH = str(pathlib.Path(__file__).parent / "face_landmarker.task")

# MediaPipe 478-landmark eye indices (6 points per eye for EAR)
LEFT_EYE  = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33,  160, 158, 133, 153, 144]

EAR_CLOSED   = 0.22   # below this = eye shut
BLINK_TARGET = 3      # blinks needed to trigger
BLINK_WINDOW = 4.0    # seconds to land all 3 blinks in


def _ear(landmarks, indices):
    pts = np.array([(landmarks[i].x, landmarks[i].y) for i in indices])
    A = np.linalg.norm(pts[1] - pts[5])
    B = np.linalg.norm(pts[2] - pts[4])
    C = np.linalg.norm(pts[0] - pts[3])
    return (A + B) / (2.0 * C + 1e-6)


class BlinkDetector:
    def __init__(self):
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._closed = False
        self._blink_times = []

    def update(self, rgb_frame):
        """Call every frame. Returns True exactly once when 3 blinks are detected."""
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(img)

        if not result.face_landmarks:
            return False

        lm = result.face_landmarks[0]
        avg_ear = (_ear(lm, LEFT_EYE) + _ear(lm, RIGHT_EYE)) / 2.0

        now = time.time()

        if avg_ear < EAR_CLOSED:
            self._closed = True
        elif self._closed:
            # eyes reopened — blink just completed
            self._closed = False
            self._blink_times = [t for t in self._blink_times if now - t < BLINK_WINDOW]
            self._blink_times.append(now)
            if len(self._blink_times) >= BLINK_TARGET:
                self._blink_times.clear()
                return True

        return False

    def blink_count(self):
        now = time.time()
        return len([t for t in self._blink_times if now - t < BLINK_WINDOW])

    def close(self):
        self._detector.close()
