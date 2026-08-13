import os
import pickle
import numpy as np
import cv2

KNOWN_FACES_DIR = os.path.join(os.path.dirname(__file__), "known_faces")
COSINE_THRESHOLD = 0.4   # lower = stricter

_model = None   # lazy-loaded deepface model


def _df():
    global _model
    if _model is None:
        from deepface import DeepFace
        _model = DeepFace
    return _model


def _db_path(name):
    os.makedirs(KNOWN_FACES_DIR, exist_ok=True)
    return os.path.join(KNOWN_FACES_DIR, f"{name}.pkl")


def load_known_faces():
    known = {}
    if not os.path.isdir(KNOWN_FACES_DIR):
        return known
    for fname in os.listdir(KNOWN_FACES_DIR):
        if fname.endswith(".pkl"):
            name = fname[:-4]
            with open(os.path.join(KNOWN_FACES_DIR, fname), "rb") as f:
                known[name] = pickle.load(f)
    return known


def save_face(name, encoding):
    path = _db_path(name)
    embeddings = []
    if os.path.exists(path):
        with open(path, "rb") as f:
            embeddings = pickle.load(f)
    embeddings.append(encoding)
    with open(path, "wb") as f:
        pickle.dump(embeddings, f)


def get_encoding(rgb_frame, bbox):
    """Extract face embedding for the face crop defined by bbox (x1,y1,x2,y2)."""
    x1, y1, x2, y2 = bbox
    face_crop = rgb_frame[y1:y2, x1:x2]
    if face_crop.size == 0:
        return None
    face_bgr = cv2.cvtColor(face_crop, cv2.COLOR_RGB2BGR)
    try:
        result = _df().represent(
            face_bgr,
            model_name="Facenet",
            enforce_detection=False,
            detector_backend="skip",
        )
        if result:
            return np.array(result[0]["embedding"])
    except Exception:
        pass
    return None


def _cosine_dist(a, b):
    denom = (np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0:
        return 1.0
    return 1.0 - np.dot(a, b) / denom


def identify(encoding, known_faces):
    """Match encoding against known faces. Returns name or None."""
    if not known_faces or encoding is None:
        return None
    best_name, best_dist = None, COSINE_THRESHOLD
    for name, embeddings in known_faces.items():
        for emb in embeddings:
            d = _cosine_dist(encoding, emb)
            if d < best_dist:
                best_dist = d
                best_name = name
    return best_name
