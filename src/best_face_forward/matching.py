"""Cross-image face matching by spatial proximity in aligned coordinate space."""

from __future__ import annotations

import logging
import math

from .config import DEFAULT_MATCH_DISTANCE_THRESHOLD
from .models import FaceRegion, PersonCluster

logger = logging.getLogger(__name__)


def _distance(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def match_faces(
    faces_per_image: list[list[FaceRegion]],
    distance_threshold: float = DEFAULT_MATCH_DISTANCE_THRESHOLD,
) -> list[PersonCluster]:
    """Match faces across images into person clusters.

    Seeds clusters from the image with the most detected faces, then
    greedily assigns faces from other images by nearest-center distance.
    """
    if not faces_per_image or all(len(f) == 0 for f in faces_per_image):
        return []

    # Find the image with the most faces to seed clusters
    seed_index = max(range(len(faces_per_image)), key=lambda i: len(faces_per_image[i]))
    seed_faces = faces_per_image[seed_index]

    clusters: list[PersonCluster] = []
    for pid, face in enumerate(seed_faces):
        cluster = PersonCluster(person_id=pid, faces=[face])
        clusters.append(cluster)

    # Match faces from remaining images
    for img_idx, faces in enumerate(faces_per_image):
        if img_idx == seed_index:
            continue

        for face in faces:
            best_cluster = None
            best_dist = float("inf")

            for cluster in clusters:
                # Use the average center of existing faces in the cluster
                cx = sum(f.center[0] for f in cluster.faces) / len(cluster.faces)
                cy = sum(f.center[1] for f in cluster.faces) / len(cluster.faces)
                d = _distance(face.center, (cx, cy))
                if d < best_dist:
                    best_dist = d
                    best_cluster = cluster

            if best_cluster is not None and best_dist < distance_threshold:
                best_cluster.faces.append(face)
            else:
                # New person not seen in the seed image
                new_id = len(clusters)
                clusters.append(PersonCluster(person_id=new_id, faces=[face]))

    logger.info("Matched faces into %d person clusters", len(clusters))
    return clusters


def select_best_faces(clusters: list[PersonCluster]) -> list[PersonCluster]:
    """For each cluster, pick the face with the highest quality_score."""
    for cluster in clusters:
        if cluster.faces:
            cluster.best_face = max(cluster.faces, key=lambda f: f.quality_score)
            logger.debug(
                "Person %d: best face from image %d (score=%.3f)",
                cluster.person_id,
                cluster.best_face.image_index,
                cluster.best_face.quality_score,
            )
    return clusters
