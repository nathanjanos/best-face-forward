"""Tests for face detection and scoring."""

import pytest

from best_face_forward.detection import FaceAnalyzer


@pytest.fixture(scope="session")
def analyzer():
    with FaceAnalyzer() as a:
        yield a


@pytest.fixture(scope="session")
def all_faces(analyzer, loaded_images):
    """Detect faces in all loaded images."""
    return [analyzer.detect(img, i) for i, img in enumerate(loaded_images)]


def test_detects_faces(all_faces):
    """Should detect faces in each image."""
    for i, faces in enumerate(all_faces):
        assert len(faces) > 0, f"No faces detected in image {i}"


def test_face_count_range(all_faces):
    """Each image should have a reasonable number of faces (group photo)."""
    for faces in all_faces:
        assert len(faces) >= 5, f"Expected at least 5 faces, got {len(faces)}"


def test_quality_scores_in_range(all_faces):
    """All quality scores should be between 0 and 1."""
    for faces in all_faces:
        for face in faces:
            assert 0.0 <= face.quality_score <= 1.0, (
                f"Quality score {face.quality_score} out of range"
            )


def test_gaze_scores_in_range(all_faces):
    """Gaze scores should be between 0 and 1."""
    for faces in all_faces:
        for face in faces:
            assert 0.0 <= face.gaze_score <= 1.0


def test_smile_scores_in_range(all_faces):
    """Smile scores should be between 0 and 1."""
    for faces in all_faces:
        for face in faces:
            assert 0.0 <= face.smile_score <= 1.0


def test_landmarks_shape(all_faces):
    """Each face should have 478 landmarks with x, y, z."""
    for faces in all_faces:
        for face in faces:
            assert face.landmarks.shape == (478, 3)


def test_blendshapes_populated(all_faces):
    """Faces should have blendshape data."""
    for faces in all_faces:
        for face in faces:
            assert len(face.blendshapes) > 0


def test_body_forward_scores_in_range(all_faces):
    """Body-forward scores should be between 0 and 1."""
    for faces in all_faces:
        for face in faces:
            assert 0.0 <= face.body_forward_score <= 1.0
