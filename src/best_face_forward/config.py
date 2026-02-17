"""Model download and configuration defaults."""

from __future__ import annotations

import logging
import urllib.request
from pathlib import Path

logger = logging.getLogger(__name__)

CACHE_DIR = Path.home() / ".cache" / "best-face-forward" / "models"

# MediaPipe FaceLandmarker model
LANDMARKER_FILENAME = "face_landmarker_v2_with_blendshapes.task"
LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models"
    "/face_landmarker/face_landmarker/float16/latest/face_landmarker.task"
)

# OpenCV YuNet face detector (better for group photos with small faces)
YUNET_FILENAME = "yunet_face_detection_2023mar.onnx"
YUNET_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main"
    "/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
)

# Default pipeline parameters
DEFAULT_MAX_FACES = 25
DEFAULT_DETECTION_CONFIDENCE = 0.3
DEFAULT_MATCH_DISTANCE_THRESHOLD = 80.0
DEFAULT_ORB_FEATURES = 5000


def _download(url: str, dest: Path) -> Path:
    """Download a file with atomic write."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    try:
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return dest


def ensure_landmarker_downloaded() -> Path:
    """Download the MediaPipe face landmarker model if not cached."""
    path = CACHE_DIR / LANDMARKER_FILENAME
    if path.exists():
        logger.debug("Landmarker model cached at %s", path)
        return path
    logger.info("Downloading face landmarker model ...")
    _download(LANDMARKER_URL, path)
    logger.info("Landmarker model ready.")
    return path


def ensure_yunet_downloaded() -> Path:
    """Download the YuNet face detection model if not cached."""
    path = CACHE_DIR / YUNET_FILENAME
    if path.exists():
        logger.debug("YuNet model cached at %s", path)
        return path
    logger.info("Downloading YuNet face detector model ...")
    _download(YUNET_URL, path)
    logger.info("YuNet model ready.")
    return path


def ensure_models_downloaded() -> tuple[Path, Path]:
    """Download both required models and return their paths."""
    return ensure_yunet_downloaded(), ensure_landmarker_downloaded()
