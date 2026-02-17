"""End-to-end pipeline test."""

from best_face_forward.loading import OUTPUT_FILENAME
from best_face_forward.pipeline import run_pipeline


def test_pipeline_produces_output(test_images_dir):
    """Full pipeline should produce a blended.jpg output."""
    result = run_pipeline(test_images_dir)
    assert result.output_image is not None
    assert result.output_image.shape == result.aligned_images[result.reference_index].shape
    assert len(result.persons) > 0

    output_path = test_images_dir / OUTPUT_FILENAME
    assert output_path.exists()
    # Clean up
    output_path.unlink()
