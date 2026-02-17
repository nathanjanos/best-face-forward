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
    reference_index: int,
    distance_threshold: float = DEFAULT_MATCH_DISTANCE_THRESHOLD,
) -> list[PersonCluster]:
    """Match faces across images into person clusters.

    Seeds clusters from the REFERENCE image so that only faces with a known
    position in the reference can be blended.  Faces from other images that
    don't match any reference face are ignored (they would create ghost faces).
    """
    if not faces_per_image or all(len(f) == 0 for f in faces_per_image):
        return []

    # Seed clusters from the reference image only
    ref_faces = faces_per_image[reference_index]
    clusters: list[PersonCluster] = []
    for pid, face in enumerate(ref_faces):
        cluster = PersonCluster(person_id=pid, faces=[face])
        clusters.append(cluster)

    if not clusters:
        return []

    # Match faces from all other images to reference-seeded clusters
    for img_idx, faces in enumerate(faces_per_image):
        if img_idx == reference_index:
            continue

        # Use Hungarian-style greedy matching: closest pair first, no double-assignment
        unmatched_faces = list(faces)
        claimed_clusters: set[int] = set()

        # Build all (face, cluster, distance) pairs
        pairs = []
        for fi, face in enumerate(unmatched_faces):
            for ci, cluster in enumerate(clusters):
                # Use the reference face center (first face in the cluster) for matching
                ref_center = cluster.faces[0].center
                d = _distance(face.center, ref_center)
                if d < distance_threshold:
                    pairs.append((d, fi, ci))

        # Sort by distance and greedily assign
        pairs.sort()
        matched_faces: set[int] = set()
        for d, fi, ci in pairs:
            if fi in matched_faces or ci in claimed_clusters:
                continue
            clusters[ci].faces.append(unmatched_faces[fi])
            matched_faces.add(fi)
            claimed_clusters.add(ci)

    for cluster in clusters:
        n_images = len({f.image_index for f in cluster.faces})
        logger.debug(
            "Person %d: %d faces across %d images",
            cluster.person_id,
            len(cluster.faces),
            n_images,
        )

    logger.info(
        "Matched faces into %d person clusters (anchored to reference image %d)",
        len(clusters),
        reference_index,
    )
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
