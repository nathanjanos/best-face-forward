"""Click CLI for Best Face Forward."""

from __future__ import annotations

import logging
import sys

import click

from .config import ensure_models_downloaded
from .pipeline import run_pipeline


@click.group()
def cli() -> None:
    """Best Face Forward — blend group photos so everyone faces the camera."""


@cli.command()
@click.argument("input_dir", type=click.Path(exists=True, file_okay=False))
@click.option("--max-faces", default=25, show_default=True, help="Max faces to detect per image.")
@click.option(
    "--detection-confidence",
    default=0.3,
    show_default=True,
    help="Minimum face detection confidence.",
)
@click.option("--verbose", "-v", is_flag=True, help="Enable verbose logging.")
def blend(input_dir: str, max_faces: int, detection_confidence: float, verbose: bool) -> None:
    """Blend the best faces from photos in INPUT_DIR into blended.jpg."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(levelname)s: %(message)s",
        stream=sys.stderr,
    )

    result = run_pipeline(
        input_dir,
        max_faces=max_faces,
        detection_confidence=detection_confidence,
    )

    n_swapped = sum(
        1
        for p in result.persons
        if p.best_face is not None and p.best_face.image_index != result.reference_index
    )
    click.echo(
        f"Done! Blended {n_swapped} face(s) from other images into the composite. "
        f"({len(result.persons)} people detected across {len(result.images)} images)"
    )


@cli.command("download-models")
def download_models() -> None:
    """Download all required models (YuNet + MediaPipe face landmarker)."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s", stream=sys.stderr)
    yunet_path, landmarker_path = ensure_models_downloaded()
    click.echo(f"YuNet model ready at {yunet_path}")
    click.echo(f"Landmarker model ready at {landmarker_path}")
