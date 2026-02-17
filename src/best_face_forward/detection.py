"""Face detection, gaze/smile/pose scoring.

Two-stage approach:
  1. YuNet (OpenCV) for robust face detection in group photos
  2. MediaPipe FaceLandmarker on each face crop for 478 landmarks + blendshapes
"""

from __future__ import annotations

import logging
import math

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    FaceLandmarker,
    FaceLandmarkerOptions,
    RunningMode,
)

from .config import (
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_MAX_FACES,
    ensure_landmarker_downloaded,
    ensure_yunet_downloaded,
)
from .models import FaceRegion

logger = logging.getLogger(__name__)

# MediaPipe face-oval contour indices (used for mask generation in blending)
FACE_OVAL_INDICES = [
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288,
    397, 365, 379, 378, 400, 377, 152, 148, 176, 149, 150, 136,
    172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109,
]

# 3D canonical face model points for solvePnP (nose, chin, eyes, mouth)
CANONICAL_3D = np.array(
    [
        [0.0, 0.0, 0.0],  # nose tip (1)
        [0.0, -330.0, -65.0],  # chin (152)
        [-225.0, 170.0, -135.0],  # left eye left corner (33)
        [225.0, 170.0, -135.0],  # right eye right corner (263)
        [-150.0, -150.0, -125.0],  # left mouth corner (61)
        [150.0, -150.0, -125.0],  # right mouth corner (291)
    ],
    dtype=np.float64,
)
CANONICAL_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]


class FaceAnalyzer:
    """Two-stage face analyzer: YuNet detection + MediaPipe landmarking."""

    def __init__(
        self,
        max_faces: int = DEFAULT_MAX_FACES,
        detection_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
    ):
        self._max_faces = max_faces
        self._detection_confidence = detection_confidence

        # YuNet face detector
        yunet_path = ensure_yunet_downloaded()
        # Create with dummy size; will recreate per image
        self._yunet_path = str(yunet_path)

        # MediaPipe face landmarker (runs on face crops)
        landmarker_path = ensure_landmarker_downloaded()
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(landmarker_path)),
            running_mode=RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.1,
            min_face_presence_confidence=0.1,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)

    def detect(self, image: np.ndarray, image_index: int = 0) -> list[FaceRegion]:
        """Detect faces in a BGR image and return scored FaceRegion objects."""
        h, w = image.shape[:2]

        # Stage 1: YuNet face detection
        yunet = cv2.FaceDetectorYN.create(
            self._yunet_path,
            "",
            (w, h),
            score_threshold=self._detection_confidence,
            nms_threshold=0.3,
            top_k=self._max_faces,
        )
        _, detections = yunet.detect(image)

        if detections is None or len(detections) == 0:
            logger.info("No faces detected in image %d", image_index)
            return []

        # Stage 2: For each detected face, crop and run FaceLandmarker
        faces: list[FaceRegion] = []
        for det in detections:
            face = self._analyze_face(image, det, image_index)
            if face is not None:
                faces.append(face)

        logger.info("Detected %d faces in image %d", len(faces), image_index)
        return faces

    def _analyze_face(
        self,
        image: np.ndarray,
        detection: np.ndarray,
        image_index: int,
    ) -> FaceRegion | None:
        """Run FaceLandmarker on a face crop and map landmarks back."""
        h, w = image.shape[:2]
        fx, fy, fw, fh = int(detection[0]), int(detection[1]), int(detection[2]), int(detection[3])

        # Expand crop by 2x for FaceLandmarker's internal detector
        cx = fx + fw / 2
        cy = fy + fh / 2
        crop_size = max(fw, fh) * 2.0
        x1 = max(0, int(cx - crop_size / 2))
        y1 = max(0, int(cy - crop_size / 2))
        x2 = min(w, int(cx + crop_size / 2))
        y2 = min(h, int(cy + crop_size / 2))

        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return None

        crop_rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        crop_rgb = np.ascontiguousarray(crop_rgb)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=crop_rgb)

        result = self._landmarker.detect(mp_image)
        if not result.face_landmarks:
            # Fallback: create a basic FaceRegion from YuNet detection only
            return self._basic_face_region(detection, image, image_index)

        # Use the first detected face in the crop
        face_lm = result.face_landmarks[0]
        ch, cw = crop.shape[:2]

        # Map landmarks from crop coordinates back to original image coordinates
        landmarks = np.array(
            [[lm.x * cw + x1, lm.y * ch + y1, lm.z * cw] for lm in face_lm],
            dtype=np.float32,
        )

        xs = landmarks[:, 0]
        ys = landmarks[:, 1]
        bbox = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))
        center = (float(xs.mean()), float(ys.mean()))

        # Extract blendshapes
        blendshapes: dict[str, float] = {}
        if result.face_blendshapes:
            for bs in result.face_blendshapes[0]:
                blendshapes[bs.category_name] = bs.score

        # Compute scores
        gaze = _compute_gaze_score(landmarks)
        smile = _compute_smile_score(blendshapes)
        eye_open = _compute_eye_openness(blendshapes)
        yaw, pitch, roll = _compute_head_pose(landmarks, h, w, result, 0)
        sharp = _compute_sharpness(image, bbox)
        body_forward = _compute_body_forward_score(landmarks)

        yaw_score = max(0.0, 1.0 - abs(yaw) / 45.0)
        sharpness_norm = min(sharp / 500.0, 1.0)

        quality = (
            0.25 * gaze
            + 0.20 * smile
            + 0.15 * yaw_score
            + 0.15 * eye_open
            + 0.15 * body_forward
            + 0.10 * sharpness_norm
        )

        return FaceRegion(
            image_index=image_index,
            bbox=bbox,
            center=center,
            landmarks=landmarks,
            quality_score=quality,
            head_yaw=yaw,
            head_pitch=pitch,
            head_roll=roll,
            gaze_score=gaze,
            smile_score=smile,
            eye_openness=eye_open,
            sharpness=sharp,
            body_forward_score=body_forward,
            blendshapes=blendshapes,
        )

    def _basic_face_region(
        self,
        detection: np.ndarray,
        image: np.ndarray,
        image_index: int,
    ) -> FaceRegion:
        """Create a FaceRegion from YuNet detection without landmarks."""
        fx, fy, fw, fh = int(detection[0]), int(detection[1]), int(detection[2]), int(detection[3])
        bbox = (fx, fy, fw, fh)
        center = (fx + fw / 2.0, fy + fh / 2.0)

        # Generate placeholder landmarks (centered grid within bbox)
        landmarks = np.zeros((478, 3), dtype=np.float32)
        for i in range(478):
            landmarks[i, 0] = fx + fw * (i % 22) / 22
            landmarks[i, 1] = fy + fh * (i // 22) / 22

        sharp = _compute_sharpness(image, bbox)
        sharpness_norm = min(sharp / 500.0, 1.0)

        return FaceRegion(
            image_index=image_index,
            bbox=bbox,
            center=center,
            landmarks=landmarks,
            quality_score=0.10 * sharpness_norm,  # low quality — no landmark data
            sharpness=sharp,
        )

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> FaceAnalyzer:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()


def _compute_gaze_score(landmarks: np.ndarray) -> float:
    """Compute gaze score from iris position relative to eye corners."""
    if landmarks.shape[0] < 478:
        return 0.5

    # Left eye
    left_iris_center = landmarks[468:473, :2].mean(axis=0)
    left_inner = landmarks[133, :2]
    left_outer = landmarks[33, :2]
    left_top = landmarks[159, :2]
    left_bottom = landmarks[145, :2]

    # Right eye
    right_iris_center = landmarks[473:478, :2].mean(axis=0)
    right_inner = landmarks[362, :2]
    right_outer = landmarks[263, :2]
    right_top = landmarks[386, :2]
    right_bottom = landmarks[374, :2]

    # Horizontal gaze ratios
    left_h = _ratio(left_iris_center[0], left_outer[0], left_inner[0])
    right_h = _ratio(right_iris_center[0], right_inner[0], right_outer[0])

    # Vertical gaze ratios
    left_v = _ratio(left_iris_center[1], left_top[1], left_bottom[1])
    right_v = _ratio(right_iris_center[1], right_top[1], right_bottom[1])

    h_ratio = (left_h + right_h) / 2.0
    v_ratio = (left_v + right_v) / 2.0

    return max(0.0, 1.0 - 2.0 * max(abs(h_ratio - 0.5), abs(v_ratio - 0.5)))


def _ratio(val: float, low: float, high: float) -> float:
    """Normalise val between low and high to 0..1."""
    span = high - low
    if abs(span) < 1e-6:
        return 0.5
    return float(np.clip((val - low) / span, 0.0, 1.0))


def _compute_smile_score(blendshapes: dict[str, float]) -> float:
    left = blendshapes.get("mouthSmileLeft", 0.0)
    right = blendshapes.get("mouthSmileRight", 0.0)
    return (left + right) / 2.0


def _compute_eye_openness(blendshapes: dict[str, float]) -> float:
    left_blink = blendshapes.get("eyeBlinkLeft", 0.0)
    right_blink = blendshapes.get("eyeBlinkRight", 0.0)
    return max(0.0, 1.0 - max(left_blink, right_blink))


def _compute_head_pose(
    landmarks: np.ndarray,
    img_h: int,
    img_w: int,
    result: object,
    face_idx: int,
) -> tuple[float, float, float]:
    """Extract head yaw/pitch/roll.

    First tries the facial transformation matrix from MediaPipe,
    then falls back to solvePnP.
    """
    if hasattr(result, "facial_transformation_matrixes") and result.facial_transformation_matrixes:
        if face_idx < len(result.facial_transformation_matrixes):
            mat = np.array(result.facial_transformation_matrixes[face_idx])
            if mat.shape[0] >= 3 and mat.shape[1] >= 3:
                R = mat[:3, :3]
                yaw, pitch, roll = _rotation_matrix_to_euler(R)
                return yaw, pitch, roll

    return _solve_pnp_pose(landmarks, img_h, img_w)


def _rotation_matrix_to_euler(R: np.ndarray) -> tuple[float, float, float]:
    """Convert a 3x3 rotation matrix to Euler angles (yaw, pitch, roll) in degrees."""
    sy = math.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
    singular = sy < 1e-6
    if not singular:
        pitch = math.atan2(R[2, 1], R[2, 2])
        yaw = math.atan2(-R[2, 0], sy)
        roll = math.atan2(R[1, 0], R[0, 0])
    else:
        pitch = math.atan2(-R[1, 2], R[1, 1])
        yaw = math.atan2(-R[2, 0], sy)
        roll = 0.0
    return math.degrees(yaw), math.degrees(pitch), math.degrees(roll)


def _solve_pnp_pose(
    landmarks: np.ndarray, img_h: int, img_w: int
) -> tuple[float, float, float]:
    """Estimate head pose via solvePnP with 6 canonical points."""
    image_pts = np.array(
        [landmarks[idx, :2] for idx in CANONICAL_LANDMARK_IDS],
        dtype=np.float64,
    )
    focal = img_w
    cam_matrix = np.array(
        [[focal, 0, img_w / 2], [0, focal, img_h / 2], [0, 0, 1]],
        dtype=np.float64,
    )
    dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    success, rvec, _ = cv2.solvePnP(
        CANONICAL_3D, image_pts, cam_matrix, dist_coeffs, flags=cv2.SOLVEPNP_ITERATIVE
    )
    if not success:
        return 0.0, 0.0, 0.0

    R, _ = cv2.Rodrigues(rvec)
    return _rotation_matrix_to_euler(R)


def _compute_sharpness(image: np.ndarray, bbox: tuple[int, int, int, int]) -> float:
    """Laplacian variance of the face crop as a sharpness measure."""
    x, y, w, h = bbox
    ih, iw = image.shape[:2]
    x1 = max(0, x)
    y1 = max(0, y)
    x2 = min(iw, x + w)
    y2 = min(ih, y + h)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    crop = image[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def _compute_body_forward_score(landmarks: np.ndarray) -> float:
    """Estimate body-forward orientation from jaw contour asymmetry.

    When a person's body is turned but their head compensates to face
    the camera, the jaw contour becomes asymmetric — the distance from
    nose tip to left jaw edge vs. right jaw edge differs.
    """
    if landmarks.shape[0] < 478:
        return 0.5

    nose_tip = landmarks[1, :2]
    left_jaw = landmarks[234, :2]
    right_jaw = landmarks[454, :2]

    d_left = float(np.linalg.norm(nose_tip - left_jaw))
    d_right = float(np.linalg.norm(nose_tip - right_jaw))

    denom = d_left + d_right
    if denom < 1e-6:
        return 0.5

    asymmetry = abs(d_left - d_right) / denom
    return max(0.0, 1.0 - asymmetry * 3.0)
