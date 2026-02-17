"""End-to-end pipeline orchestration."""

from __future__ import annotations

import logging
from pathlib import Path

import cv2

from .alignment import align_images
from .blending import blend_faces
from .config import (
    DEFAULT_DETECTION_CONFIDENCE,
    DEFAULT_MATCH_DISTANCE_THRESHOLD,
    DEFAULT_MAX_FACES,
)
from .detection import FaceAnalyzer
from .loading import OUTPUT_FILENAME, load_image_set
from .matching import match_faces, select_best_faces
from .models import PipelineResult

logger = logging.getLogger(__name__)


def run_pipeline(
    input_dir: str | Path,
    max_faces: int = DEFAULT_MAX_FACES,
    detection_confidence: float = DEFAULT_DETECTION_CONFIDENCE,
    match_distance: float = DEFAULT_MATCH_DISTANCE_THRESHOLD,
) -> PipelineResult:
    """Run the full Best Face Forward pipeline on a directory of images."""
    input_dir = Path(input_dir)

    # 1. Load images
    logger.info("Step 1: Loading images from %s", input_dir)
    images = load_image_set(input_dir)

    # 2. Align
    logger.info("Step 2: Aligning %d images", len(images))
    aligned, homographies, ref_idx = align_images(images)

    # 3. Detect faces
    logger.info("Step 3: Detecting and scoring faces")
    with FaceAnalyzer(max_faces=max_faces, detection_confidence=detection_confidence) as analyzer:
        faces_per_image = [analyzer.detect(img, i) for i, img in enumerate(aligned)]

    total_faces = sum(len(f) for f in faces_per_image)
    logger.info("Found %d total faces across %d images", total_faces, len(images))

    # 4. Match faces across images
    logger.info("Step 4: Matching faces across images")
    persons = match_faces(faces_per_image, ref_idx, distance_threshold=match_distance)

    # 5. Select best face per person
    logger.info("Step 5: Selecting best face per person")
    persons = select_best_faces(persons)

    # 6. Blend
    logger.info("Step 6: Blending best faces into composite")
    output = blend_faces(aligned[ref_idx], aligned, persons, ref_idx)

    # 7. Save
    output_path = input_dir / OUTPUT_FILENAME
    cv2.imwrite(str(output_path), output)
    logger.info("Saved blended result to %s", output_path)

    return PipelineResult(
        reference_index=ref_idx,
        images=images,
        aligned_images=aligned,
        homographies=homographies,
        persons=persons,
        output_image=output,
    )
