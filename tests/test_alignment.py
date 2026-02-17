"""Tests for image alignment."""

import numpy as np

from best_face_forward.alignment import align_images, compute_homography


def test_identity_homography_identical_images(loaded_images):
    """Homography between an image and itself should be near-identity."""
    img = loaded_images[0]
    H = compute_homography(img, img)
    np.testing.assert_allclose(H, np.eye(3), atol=0.1)


def test_align_produces_same_shape(loaded_images):
    """All aligned images should have the same shape as the reference."""
    aligned, homographies, ref_idx = align_images(loaded_images)
    ref_shape = loaded_images[ref_idx].shape
    assert len(aligned) == len(loaded_images)
    assert len(homographies) == len(loaded_images)
    for img in aligned:
        assert img.shape == ref_shape


def test_reference_homography_is_identity(loaded_images):
    """The homography for the reference image should be identity."""
    _, homographies, ref_idx = align_images(loaded_images)
    np.testing.assert_allclose(homographies[ref_idx], np.eye(3))
