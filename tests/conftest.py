"""Shared test fixtures."""

from pathlib import Path

import pytest

from best_face_forward.loading import load_image_set

TEST_IMAGES_DIR = Path(__file__).resolve().parent.parent / "images" / "test_images_1"


@pytest.fixture(scope="session")
def test_images_dir():
    """Path to the test images directory."""
    if not TEST_IMAGES_DIR.exists():
        pytest.skip("Test images not found")
    return TEST_IMAGES_DIR


@pytest.fixture(scope="session")
def loaded_images(test_images_dir):
    """Load and orient all test images (session-scoped for speed)."""
    return load_image_set(test_images_dir)
