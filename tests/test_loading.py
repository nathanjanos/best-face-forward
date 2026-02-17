"""Tests for image loading."""

from best_face_forward.loading import load_and_orient


def test_load_correct_count(loaded_images):
    """Should load all 6 test images."""
    assert len(loaded_images) == 6


def test_exif_orientation(test_images_dir):
    """EXIF-transposed image should have portrait dimensions (width < height)."""
    first_image = sorted(test_images_dir.iterdir())[0]
    img = load_and_orient(first_image)
    h, w = img.shape[:2]
    # These are portrait photos — height should be larger than width
    assert h > w, f"Expected portrait orientation, got {w}x{h}"


def test_images_are_bgr(loaded_images):
    """Loaded images should be 3-channel BGR."""
    for img in loaded_images:
        assert img.ndim == 3
        assert img.shape[2] == 3


def test_all_same_dimensions(loaded_images):
    """All images from the same session should have the same dimensions."""
    shapes = {img.shape[:2] for img in loaded_images}
    assert len(shapes) == 1, f"Expected uniform dimensions, got {shapes}"
