# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Best Face Forward is a photo editing application that takes a series of group photos and blends them so that everyone is facing the camera. It detects faces, scores them on forward-facing gaze + smile quality, and composites the best face for each person into a single output image.

## Tech Stack

- **Language:** Python 3.12 (MediaPipe doesn't support 3.13+)
- **Package manager:** uv
- **Face detection:** OpenCV YuNet (robust for group photos with small faces)
- **Face landmarks/blendshapes:** MediaPipe FaceLandmarker (478 landmarks, 52 blendshapes)
- **Image alignment:** OpenCV ORB + RANSAC homography
- **Face blending:** OpenCV seamlessClone
- **EXIF handling:** Pillow
- **CLI:** Click
- **Linter:** Ruff
- **Testing:** pytest

## Build / Run / Test Commands

```bash
# Install dependencies
uv sync

# Download models (auto-downloaded on first run too)
uv run python -m best_face_forward download-models

# Run the pipeline on a directory of photos
uv run python -m best_face_forward blend images/test_images_1/ --verbose

# Lint
uv run ruff check src/ tests/

# Run tests
uv run pytest tests/ -v
```

## Architecture

```
src/best_face_forward/
  cli.py         # Click CLI (blend, download-models commands)
  pipeline.py    # End-to-end orchestration
  loading.py     # EXIF-aware image loading (Pillow → OpenCV BGR)
  alignment.py   # ORB feature matching + homography alignment
  detection.py   # Two-stage: YuNet detection + MediaPipe landmarks/scoring
  matching.py    # Cross-image face matching by spatial proximity
  blending.py    # Seamless face compositing (cv2.seamlessClone)
  models.py      # Dataclasses (FaceRegion, PersonCluster, PipelineResult)
  config.py      # Model download, default parameters
```

### Pipeline Steps
1. Load & orient images from input directory
2. Align all images to reference (middle image) via ORB + RANSAC homography
3. Detect faces with YuNet, then run MediaPipe FaceLandmarker on each face crop
4. Score each face: gaze (30%), smile (25%), head yaw (20%), eye openness (15%), sharpness (10%)
5. Match faces across images into person clusters by spatial proximity
6. Select best face per person
7. Blend best faces into composite using seamlessClone
8. Save as `blended.jpg` in the input directory
