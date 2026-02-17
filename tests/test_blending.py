"""Tests for face blending."""

import numpy as np

from best_face_forward.blending import create_face_mask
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
