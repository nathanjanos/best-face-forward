"""Seamless face compositing using OpenCV seamlessClone."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from .detection import FACE_OVAL_INDICES
from .models import FaceRegion, PersonCluster

logger = logging.getLogger(__name__)


def create_face_mask(
    face: FaceRegion,
    image_shape: tuple[int, ...],
    expansion: float = 1.05,
    blur_size: int = 15,
) -> np.ndarray:
    """Create a soft mask from the FACE_OVAL landmarks of a face.

    The mask is a single-channel uint8 image (0-255).
    Uses a tight expansion (1.05x) to avoid leaking surrounding context.
    """
    h, w = image_shape[:2]
    oval_pts = face.landmarks[FACE_OVAL_INDICES, :2].astype(np.int32)

    # Expand the hull slightly around the centroid
    cx, cy = face.center
    expanded = []
    for pt in oval_pts:
        dx = pt[0] - cx
        dy = pt[1] - cy
        expanded.append([int(cx + dx * expansion), int(cy + dy * expansion)])
    expanded = np.array(expanded, dtype=np.int32)

    hull = cv2.convexHull(expanded)

    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    # Soften edges
    if blur_size > 0:
        mask = cv2.GaussianBlur(mask, (blur_size, blur_size), 0)

    return mask


def blend_faces(
    reference_image: np.ndarray,
    aligned_images: list[np.ndarray],
    persons: list[PersonCluster],
    reference_index: int,
) -> np.ndarray:
    """Blend the best face for each person into the reference image.

    Each PersonCluster is anchored to a reference face (faces[0]).
    The blend is placed at the REFERENCE face's center to prevent misalignment.
    Faces already from the reference image are skipped.
    Processes faces top-to-bottom (by y-coordinate) to minimise overlap artifacts.
    """
    result = reference_image.copy()

    # Collect (reference_face, best_face) pairs that need blending
    to_blend: list[tuple[FaceRegion, FaceRegion]] = []
    for person in persons:
        if person.best_face is None:
            continue
        if person.best_face.image_index == reference_index:
            continue
        # faces[0] is always the reference face (set by matching.py)
        ref_face = person.faces[0]
        to_blend.append((ref_face, person.best_face))

    # Sort by y-coordinate of reference face (top first = back-to-front)
    to_blend.sort(key=lambda pair: pair[0].center[1])

    for ref_face, best_face in to_blend:
        source = aligned_images[best_face.image_index]
        mask = create_face_mask(best_face, result.shape)

        # Place at the REFERENCE face's center, not the source face's center
        center = (int(ref_face.center[0]), int(ref_face.center[1]))

        # Clamp center to valid range for seamlessClone
        h, w = result.shape[:2]
        center = (max(1, min(center[0], w - 2)), max(1, min(center[1], h - 2)))

        try:
            result = cv2.seamlessClone(source, result, mask, center, cv2.NORMAL_CLONE)
            logger.info(
                "Blended face for person %d (from image %d) at (%d, %d)",
                ref_face.image_index,
                best_face.image_index,
                center[0],
                center[1],
            )
        except cv2.error as e:
            logger.warning("seamlessClone failed, falling back to alpha blend: %s", e)
            result = _alpha_blend(source, result, mask)

    return result


def _alpha_blend(
    source: np.ndarray, target: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """Simple alpha-blend fallback."""
    alpha = mask.astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]
    blended = (source.astype(np.float32) * alpha + target.astype(np.float32) * (1 - alpha))
    return blended.astype(np.uint8)
