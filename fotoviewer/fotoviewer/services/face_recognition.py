"""Face detection and recognition embeddings for recognizing people.

Faces are detected with OpenCV's YuNet and described by SFace embeddings: 128 values
per face, trained to tell people apart (unlike the general-purpose SigLIP2 embeddings
used for recognizing individuals, which mostly encode "a person" rather than "who").
Both models are small ONNX files that run on the CPU via OpenCV, so face indexing does
not compete with the other models for GPU memory.
"""

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

from fotoviewer.services.restoration.tools import SFACE_WEIGHTS, YUNET_WEIGHTS, WeightFile, download_weights

EMBEDDING_SIZE = 128
# Long side of the copy faces are detected on: faces are found reliably at this size and
# JPEG decoding can downscale while reading (draft mode), which dominates the run time.
ANALYSIS_MAX_SIDE = 1600
DETECTION_SCORE = 0.8
# Faces narrower than this (in pixels of the analysis copy) are too small to recognize.
MIN_FACE_SIZE = 40
# Identifies the models and preprocessing; a change makes the face index rebuild itself.
FACE_MODEL_KEY = f"{YUNET_WEIGHTS.filename}|{SFACE_WEIGHTS.filename}|{ANALYSIS_MAX_SIDE}|{MIN_FACE_SIZE}|v1"


@dataclass(frozen=True)
class DetectedFace:
    box: tuple[int, int, int, int]  # x, y, width, height in pixels of the upright photo
    embedding: np.ndarray  # (128,), L2-normalized


def face_id(relative_path: str, box: tuple[int, int, int, int]) -> str:
    """Stable id of a face: the photo and the face's box. Detection is deterministic, so
    an unchanged photo yields the same ids on every indexing run."""
    return f"{relative_path}#{','.join(str(v) for v in box)}"


def parse_face_id(value: str) -> tuple[str, tuple[int, int, int, int]]:
    """Inverse of face_id. Raises ValueError for malformed ids."""
    path, sep, box = value.rpartition("#")
    parts = box.split(",")
    if not sep or not path or len(parts) != 4:
        raise ValueError(value)
    x, y, w, h = (int(p) for p in parts)
    return path, (x, y, w, h)


def encode_face(face: DetectedFace) -> np.ndarray:
    """Index row of a face: the embedding followed by its box (the index stores one
    feature row per entry, labeled with the photo path)."""
    return np.concatenate([face.embedding, np.array(face.box, dtype=np.float32)]).astype(np.float32)[None]


def decode_faces(rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Splits index rows into (embeddings (N, 128), boxes (N, 4) int)."""
    rows = np.asarray(rows, dtype=np.float32).reshape(-1, EMBEDDING_SIZE + 4)
    return rows[:, :EMBEDDING_SIZE], rows[:, EMBEDDING_SIZE:].round().astype(int)


def load_upright(image: Image.Image, max_side: int = ANALYSIS_MAX_SIDE) -> tuple[Image.Image, float]:
    """Returns the EXIF-oriented RGB photo downscaled to max_side and the factor from
    full-size to downscaled coordinates."""
    width, height = image.size  # before draft(), which may already reduce the size
    if image.getexif().get(0x0112, 1) in (5, 6, 7, 8):  # rotated by 90°
        width, height = height, width
    image.draft("RGB", (max_side, max_side))
    upright = ImageOps.exif_transpose(image).convert("RGB")
    upright.thumbnail((max_side, max_side))
    return upright, upright.width / width


class FaceAnalyzer:
    """Detects faces and computes their embeddings. Weights are downloaded into model_dir
    on first use."""

    def __init__(self, model_dir: str, downloader=download_weights) -> None:
        self._model_dir = Path(model_dir)
        self._downloader = downloader
        self._recognizer = None
        self._lock = threading.Lock()

    def _weights(self, weights: WeightFile) -> Path:
        path = self._model_dir / weights.filename
        if not path.is_file():
            self._downloader(weights, path, None)
        return path

    def _ensure_recognizer(self):
        with self._lock:
            if self._recognizer is None:
                self._recognizer = cv2.FaceRecognizerSF.create(str(self._weights(SFACE_WEIGHTS)), "")
            return self._recognizer

    def analyze_rgb(self, rgb: np.ndarray, scale: float = 1.0) -> list[DetectedFace]:
        """Faces of an RGB array (H, W, 3); boxes are divided by scale, i.e. converted to
        the coordinates of a photo that is 1/scale times as large."""
        recognizer = self._ensure_recognizer()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        height, width = bgr.shape[:2]
        # A detector is created per call: OpenCV DNN objects are not safe to share between threads.
        detector = cv2.FaceDetectorYN.create(str(self._weights(YUNET_WEIGHTS)), "", (width, height), DETECTION_SCORE)
        _, rows = detector.detect(bgr)
        faces = []
        for row in rows if rows is not None else []:
            if row[2] < MIN_FACE_SIZE:
                continue
            with self._lock:
                embedding = recognizer.feature(recognizer.alignCrop(bgr, row))[0].astype(np.float32)
            embedding /= np.linalg.norm(embedding) or 1.0
            x, y, w, h = (round(float(v) / scale) for v in row[:4])
            box = (max(0, x), max(0, y), w, h)
            faces.append(DetectedFace(box=box, embedding=embedding))
        return faces

    def analyze(self, image: Image.Image) -> list[DetectedFace]:
        """Faces of a photo; boxes refer to the full-size, EXIF-oriented photo."""
        upright, scale = load_upright(image)
        return self.analyze_rgb(np.array(upright), scale)
