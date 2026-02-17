"""Tests for cross-image face matching."""

import pytest

from best_face_forward.detection import FaceAnalyzer
from best_face_forward.matching import match_faces, select_best_faces


@pytest.fixture(scope="session")
def aligned_data(loaded_images):
    from best_face_forward.alignment import align_images

    aligned, _, ref_idx = align_images(loaded_images)
    return aligned, ref_idx


@pytest.fixture(scope="session")
def faces_per_image(aligned_data):
    aligned, _ = aligned_data
    with FaceAnalyzer() as analyzer:
        return [analyzer.detect(img, i) for i, img in enumerate(aligned)]


@pytest.fixture(scope="session")
def person_clusters(faces_per_image, aligned_data):
    _, ref_idx = aligned_data
    return match_faces(faces_per_image, ref_idx)


def test_clusters_created(person_clusters):
    """Should produce person clusters."""
    assert len(person_clusters) > 0


def test_cluster_count_reasonable(person_clusters):
    """Should have a reasonable number of person clusters for a group photo."""
    assert len(person_clusters) >= 5


def test_clusters_have_faces(person_clusters):
    """Each cluster should have at least one face."""
    for cluster in person_clusters:
        assert len(cluster.faces) >= 1


def test_multi_image_clusters(person_clusters):
    """At least some clusters should have faces from multiple images."""
    multi = [c for c in person_clusters if len(c.faces) > 1]
    assert len(multi) > 0, "No clusters with faces from multiple images"


def test_select_best_faces(person_clusters):
    """select_best_faces should set best_face for each cluster."""
    clusters = select_best_faces(person_clusters)
    for cluster in clusters:
        assert cluster.best_face is not None
        assert cluster.best_face.quality_score >= 0.0
