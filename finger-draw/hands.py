import pathlib
import mediapipe as mp

MODEL_PATH = str(pathlib.Path(__file__).parent / "hand_landmarker.task")


class HandTracker:
    def __init__(self, num_hands=1):
        BaseOptions = mp.tasks.BaseOptions
        HandLandmarker = mp.tasks.vision.HandLandmarker
        HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
        VisionRunningMode = mp.tasks.vision.RunningMode

        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=VisionRunningMode.IMAGE,
            num_hands=num_hands,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._detector = HandLandmarker.create_from_options(options)

    def detect(self, rgb_frame):
        """Returns list of landmark lists (one per hand), or empty list."""
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        result = self._detector.detect(img)
        return result.hand_landmarks

    def close(self):
        self._detector.close()
