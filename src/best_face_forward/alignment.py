"""Image alignment via ORB feature matching and homography."""

from __future__ import annotations

import logging

import cv2
import numpy as np

from .config import DEFAULT_ORB_FEATURES

logger = logging.getLogger(__name__)


def select_reference_index(n_images: int) -> int:
    """Select the middle image as reference to minimise warp distortion."""
    return n_images // 2


def compute_homography(
    source: np.ndarray,
    target: np.ndarray,
    n_features: int = DEFAULT_ORB_FEATURES,
) -> np.ndarray:
    """Compute homography from *source* to *target* using ORB + RANSAC.

    Returns the 3x3 homography matrix, or an identity matrix on failure.
    """
    gray_src = cv2.cvtColor(source, cv2.COLOR_BGR2GRAY)
    gray_tgt = cv2.cvtColor(target, cv2.COLOR_BGR2GRAY)

    orb = cv2.ORB_create(nfeatures=n_features)
    kp1, des1 = orb.detectAndCompute(gray_src, None)
    kp2, des2 = orb.detectAndCompute(gray_tgt, None)

    if des1 is None or des2 is None or len(kp1) < 4 or len(kp2) < 4:
        logger.warning("Not enough features for matching; using identity homography.")
        return np.eye(3, dtype=np.float64)

    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    raw_matches = bf.knnMatch(des1, des2, k=2)

    # Lowe's ratio test
    good = []
    for pair in raw_matches:
        if len(pair) == 2:
            m, n = pair
            if m.distance < 0.75 * n.distance:
                good.append(m)

    if len(good) < 4:
        logger.warning("Too few good matches (%d); using identity homography.", len(good))
        return np.eye(3, dtype=np.float64)

    src_pts = np.float32([kp1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        logger.warning("Homography estimation failed; using identity.")
        return np.eye(3, dtype=np.float64)

    inliers = mask.ravel().sum() if mask is not None else 0
    logger.debug("Homography: %d/%d inliers", inliers, len(good))
    return H


def align_images(
    images: list[np.ndarray],
    reference_index: int | None = None,
    n_features: int = DEFAULT_ORB_FEATURES,
) -> tuple[list[np.ndarray], list[np.ndarray], int]:
    """Align all images to a common reference frame.

    Returns (aligned_images, homographies, reference_index).
    """
    if reference_index is None:
        reference_index = select_reference_index(len(images))

    ref = images[reference_index]
    h, w = ref.shape[:2]

    aligned = []
    homographies = []

    for i, img in enumerate(images):
        if i == reference_index:
            aligned.append(ref.copy())
            homographies.append(np.eye(3, dtype=np.float64))
            continue

        H = compute_homography(img, ref, n_features=n_features)
        warped = cv2.warpPerspective(img, H, (w, h))
        aligned.append(warped)
        homographies.append(H)
        logger.info("Aligned image %d to reference %d", i, reference_index)

    return aligned, homographies, reference_index
