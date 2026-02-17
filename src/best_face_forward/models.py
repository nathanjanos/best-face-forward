"""Data classes for the Best Face Forward pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class FaceRegion:
    """A single detected face in one image."""

    image_index: int
    bbox: tuple[int, int, int, int]  # (x, y, w, h)
    center: tuple[float, float]  # (cx, cy)
    landmarks: np.ndarray  # (478, 3) — MediaPipe face mesh landmarks
    quality_score: float = 0.0
    head_yaw: float = 0.0
    head_pitch: float = 0.0
    head_roll: float = 0.0
    gaze_score: float = 0.0
    smile_score: float = 0.0
    eye_openness: float = 1.0
    sharpness: float = 0.0
    body_forward_score: float = 0.0
    blendshapes: dict[str, float] = field(default_factory=dict)


@dataclass
class PersonCluster:
    """A person tracked across multiple images."""

    person_id: int
    faces: list[FaceRegion] = field(default_factory=list)
    best_face: FaceRegion | None = None


@dataclass
class PipelineResult:
    """Complete result of the face-blending pipeline."""

    reference_index: int
    images: list[np.ndarray]
    aligned_images: list[np.ndarray]
    homographies: list[np.ndarray]
    persons: list[PersonCluster]
    output_image: np.ndarray | None = None
