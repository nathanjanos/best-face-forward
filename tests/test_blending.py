"""Tests for face blending."""

import numpy as np

from best_face_forward.blending import (
    LEFT_EYE_OUTLINE,
    RIGHT_EYE_OUTLINE,
    create_eye_mask,
    create_face_mask,
    refine_eye_regions,
)
from best_face_forward.models import FaceRegion


def test_mask_shape():
    """Mask should match the target image dimensions."""
    landmarks = np.random.rand(478, 3).astype(np.float32) * 100 + 50
    face = FaceRegion(
        image_index=0,
        bbox=(50, 50, 100, 100),
        center=(100.0, 100.0),
        landmarks=landmarks,
    )
    mask = create_face_mask(face, (200, 300, 3))
    assert mask.shape == (200, 300)
    assert mask.dtype == np.uint8


def test_mask_has_nonzero_region():
    """Mask should contain nonzero values (the face region)."""
    landmarks = np.random.rand(478, 3).astype(np.float32) * 100 + 50
    face = FaceRegion(
        image_index=0,
        bbox=(50, 50, 100, 100),
        center=(100.0, 100.0),
        landmarks=landmarks,
    )
    mask = create_face_mask(face, (200, 300, 3))
    assert mask.max() > 0


def _make_face(center=(100.0, 100.0)):
    """Helper to create a FaceRegion with landmarks spread around a center."""
    cx, cy = center
    landmarks = np.zeros((478, 3), dtype=np.float32)
    # Place landmarks in a cluster around the center
    for i in range(478):
        landmarks[i, 0] = cx + (i % 22 - 11) * 3
        landmarks[i, 1] = cy + (i // 22 - 11) * 3
    return FaceRegion(
        image_index=0,
        bbox=(int(cx) - 50, int(cy) - 50, 100, 100),
        center=center,
        landmarks=landmarks,
    )


def test_eye_mask_shape():
    """Eye mask should match the target image dimensions."""
    face = _make_face()
    mask = create_eye_mask(face, (200, 300, 3), LEFT_EYE_OUTLINE)
    assert mask.shape == (200, 300)
    assert mask.dtype == np.uint8


def test_eye_mask_has_nonzero_region():
    """Eye mask should contain nonzero values."""
    face = _make_face()
    mask = create_eye_mask(face, (200, 300, 3), LEFT_EYE_OUTLINE)
    assert mask.max() > 0


def test_eye_mask_right_eye():
    """Right eye mask should also work."""
    face = _make_face()
    mask = create_eye_mask(face, (200, 300, 3), RIGHT_EYE_OUTLINE)
    assert mask.shape == (200, 300)
    assert mask.max() > 0


def test_refine_eye_regions_output_shape():
    """refine_eye_regions should return an image with the same shape."""
    face = _make_face(center=(150.0, 150.0))
    source = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    blended = np.random.randint(0, 255, (300, 300, 3), dtype=np.uint8)
    result = refine_eye_regions(source, blended, face, face)
    assert result.shape == blended.shape
    assert result.dtype == np.uint8


def test_blend_output_dimensions(loaded_images):
    """Blended output should have same dimensions as reference."""
    from best_face_forward.alignment import align_images
    from best_face_forward.blending import blend_faces
    from best_face_forward.detection import FaceAnalyzer
    from best_face_forward.matching import match_faces, select_best_faces

    aligned, _, ref_idx = align_images(loaded_images)
    with FaceAnalyzer() as analyzer:
        faces_per_image = [analyzer.detect(img, i) for i, img in enumerate(aligned)]
    persons = select_best_faces(match_faces(faces_per_image, ref_idx))
    result = blend_faces(aligned[ref_idx], aligned, persons, ref_idx)
    assert result.shape == aligned[ref_idx].shape
