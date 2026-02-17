"""Seamless face compositing using OpenCV seamlessClone."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from .detection import FACE_OVAL_INDICES
from .models import FaceRegion, PersonCluster

logger = logging.getLogger(__name__)

# MediaPipe eye outline landmark indices
LEFT_EYE_OUTLINE = [
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
]
RIGHT_EYE_OUTLINE = [
    362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398,
]
LEFT_IRIS = [468, 469, 470, 471, 472]
RIGHT_IRIS = [473, 474, 475, 476, 477]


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


def create_eye_mask(
    face: FaceRegion,
    image_shape: tuple[int, ...],
    eye_indices: list[int],
    expansion: float = 1.3,
) -> np.ndarray:
    """Create a soft mask from eye outline landmarks.

    Returns a single-channel uint8 mask (0-255) with heavily blurred edges
    for organic blending transitions.
    """
    h, w = image_shape[:2]
    eye_pts = face.landmarks[eye_indices, :2].astype(np.int32)

    # Expand around the eye centroid
    cx = float(eye_pts[:, 0].mean())
    cy = float(eye_pts[:, 1].mean())
    expanded = []
    for pt in eye_pts:
        dx = pt[0] - cx
        dy = pt[1] - cy
        expanded.append([int(cx + dx * expansion), int(cy + dy * expansion)])
    expanded = np.array(expanded, dtype=np.int32)

    hull = cv2.convexHull(expanded)
    mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 255)

    if np.count_nonzero(mask) == 0:
        return mask

    # Heavy blur for wide, soft feathering — eliminates hard edges
    mask = cv2.GaussianBlur(mask, (21, 21), 0)
    return mask


def refine_eye_regions(
    source: np.ndarray,
    blended: np.ndarray,
    best_face: FaceRegion,
    ref_face: FaceRegion,
) -> np.ndarray:
    """Re-blend eye regions to fix color drift from whole-face seamlessClone.

    Applies a second targeted seamlessClone on each eye, corrects LAB
    luminance, then smooths the eye boundary with a bilateral filter
    to eliminate sharp edges and non-organic shapes.
    """
    result = blended.copy()
    h, w = result.shape[:2]

    for eye_outline, iris_indices in [
        (LEFT_EYE_OUTLINE, LEFT_IRIS),
        (RIGHT_EYE_OUTLINE, RIGHT_IRIS),
    ]:
        eye_mask = create_eye_mask(best_face, result.shape, eye_outline)
        if np.count_nonzero(eye_mask) == 0:
            continue

        # Compute center from iris landmarks at reference face position
        ref_iris = ref_face.landmarks[iris_indices, :2].mean(axis=0)
        eye_center = (int(ref_iris[0]), int(ref_iris[1]))
        eye_center = (max(1, min(eye_center[0], w - 2)), max(1, min(eye_center[1], h - 2)))

        try:
            result = cv2.seamlessClone(
                source, result, eye_mask, eye_center, cv2.NORMAL_CLONE,
            )
        except cv2.error:
            logger.debug("Eye seamlessClone failed, skipping eye refinement")
            continue

        # LAB luminance correction for the eye ROI
        result = _correct_eye_luminance(source, result, best_face, eye_outline)

        # Smooth the eye boundary to remove sharp edges
        result = _smooth_eye_boundary(result, best_face, eye_outline)

    return result


def _correct_eye_luminance(
    source: np.ndarray,
    blended: np.ndarray,
    face: FaceRegion,
    eye_indices: list[int],
) -> np.ndarray:
    """Match L-channel mean/std of the eye region between source and blended."""
    eye_pts = face.landmarks[eye_indices, :2].astype(np.int32)
    x, y, ew, eh = cv2.boundingRect(eye_pts)
    h, w = blended.shape[:2]

    # Clamp to image bounds
    x1, y1 = max(0, x), max(0, y)
    x2, y2 = min(w, x + ew), min(h, y + eh)
    if x2 <= x1 or y2 <= y1:
        return blended

    src_roi = source[y1:y2, x1:x2]
    bld_roi = blended[y1:y2, x1:x2]

    if src_roi.size == 0 or bld_roi.size == 0:
        return blended

    src_lab = cv2.cvtColor(src_roi, cv2.COLOR_BGR2LAB).astype(np.float32)
    bld_lab = cv2.cvtColor(bld_roi, cv2.COLOR_BGR2LAB).astype(np.float32)

    src_mean, src_std = src_lab[:, :, 0].mean(), src_lab[:, :, 0].std()
    bld_mean, bld_std = bld_lab[:, :, 0].mean(), bld_lab[:, :, 0].std()

    if bld_std < 1e-6:
        return blended

    # Match L-channel statistics
    bld_lab[:, :, 0] = (bld_lab[:, :, 0] - bld_mean) * (src_std / bld_std) + src_mean
    bld_lab[:, :, 0] = np.clip(bld_lab[:, :, 0], 0, 255)

    corrected_roi = cv2.cvtColor(bld_lab.astype(np.uint8), cv2.COLOR_LAB2BGR)

    # Alpha-blend corrected region back (soft transition)
    eye_mask_roi = np.zeros((y2 - y1, x2 - x1), dtype=np.uint8)
    shifted_pts = eye_pts.copy()
    shifted_pts[:, 0] -= x1
    shifted_pts[:, 1] -= y1
    hull = cv2.convexHull(shifted_pts)
    cv2.fillConvexPoly(eye_mask_roi, hull, 255)
    eye_mask_roi = cv2.GaussianBlur(eye_mask_roi, (11, 11), 0)

    alpha = eye_mask_roi.astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]

    result = blended.copy()
    result[y1:y2, x1:x2] = (
        corrected_roi.astype(np.float32) * alpha
        + blended[y1:y2, x1:x2].astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)

    return result


def _smooth_eye_boundary(
    image: np.ndarray,
    face: FaceRegion,
    eye_indices: list[int],
    expansion: float = 1.6,
) -> np.ndarray:
    """Bilateral-filter the eye boundary region to remove sharp edges.

    Uses a wide expansion around the eye to capture the blend boundary,
    applies a bilateral filter (edge-preserving smooth), then feathers
    the smoothed result back into the image so only the boundary zone
    is affected — the iris/pupil detail inside is preserved.
    """
    eye_pts = face.landmarks[eye_indices, :2].astype(np.int32)
    h, w = image.shape[:2]

    # Expanded bounding rect for the smoothing region
    cx = float(eye_pts[:, 0].mean())
    cy = float(eye_pts[:, 1].mean())
    expanded = []
    for pt in eye_pts:
        dx = pt[0] - cx
        dy = pt[1] - cy
        expanded.append([int(cx + dx * expansion), int(cy + dy * expansion)])
    expanded = np.array(expanded, dtype=np.int32)
    x, y, ew, eh = cv2.boundingRect(expanded)

    # Pad the ROI slightly for filter edge effects
    pad = 4
    x1, y1 = max(0, x - pad), max(0, y - pad)
    x2, y2 = min(w, x + ew + pad), min(h, y + eh + pad)
    if x2 - x1 < 5 or y2 - y1 < 5:
        return image

    roi = image[y1:y2, x1:x2]
    smoothed_roi = cv2.bilateralFilter(roi, d=9, sigmaColor=50, sigmaSpace=50)

    # Build a ring mask: the boundary zone between the inner eye and the
    # outer expanded region — this is where blend artifacts live.
    roi_h, roi_w = roi.shape[:2]

    # Inner mask (the actual eye — protect detail here)
    inner_pts = eye_pts.copy()
    inner_pts[:, 0] -= x1
    inner_pts[:, 1] -= y1
    inner_hull = cv2.convexHull(inner_pts)
    inner_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillConvexPoly(inner_mask, inner_hull, 255)

    # Outer mask (expanded boundary zone)
    outer_pts = expanded.copy()
    outer_pts[:, 0] -= x1
    outer_pts[:, 1] -= y1
    outer_hull = cv2.convexHull(outer_pts)
    outer_mask = np.zeros((roi_h, roi_w), dtype=np.uint8)
    cv2.fillConvexPoly(outer_mask, outer_hull, 255)

    # Ring = outer minus inner — the blend boundary zone
    ring_mask = cv2.subtract(outer_mask, inner_mask)
    ring_mask = cv2.GaussianBlur(ring_mask, (15, 15), 0)

    alpha = ring_mask.astype(np.float32) / 255.0
    alpha = alpha[:, :, np.newaxis]

    result = image.copy()
    result[y1:y2, x1:x2] = (
        smoothed_roi.astype(np.float32) * alpha
        + roi.astype(np.float32) * (1.0 - alpha)
    ).astype(np.uint8)

    return result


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
            result = refine_eye_regions(source, result, best_face, ref_face)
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
