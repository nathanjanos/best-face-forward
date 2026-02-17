"""EXIF-aware image loading."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS = {".jpg", ".jpeg", ".png"}
OUTPUT_FILENAME = "blended.jpg"


def load_and_orient(path: Path) -> np.ndarray:
    """Load an image, apply EXIF orientation, and return a BGR ndarray."""
    pil_img = Image.open(path)
    pil_img = ImageOps.exif_transpose(pil_img)
    if pil_img.mode != "RGB":
        pil_img = pil_img.convert("RGB")
    arr = np.array(pil_img)
    return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)


def load_image_set(directory: Path) -> list[np.ndarray]:
    """Load all supported images from a directory, sorted by name.

    Skips the output file (blended.jpg).
    """
    directory = Path(directory)
    paths = sorted(
        p
        for p in directory.iterdir()
        if p.suffix.lower() in SUPPORTED_EXTENSIONS and p.name.lower() != OUTPUT_FILENAME
    )
    if not paths:
        raise FileNotFoundError(f"No supported images found in {directory}")

    images = []
    for p in paths:
        logger.info("Loading %s", p.name)
        images.append(load_and_orient(p))

    logger.info("Loaded %d images from %s", len(images), directory)
    return images
