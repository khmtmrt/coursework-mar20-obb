"""Unit tests for the aircraft_segmenter package using a mocked SAM2 predictor."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

from aircraft_segmenter import (
    AircraftSegmenter,
    clean_mask,
    overlay_mask,
    plot_segmentation_grid,
)


class _DummyPredictor:
    """Minimal mock of SAM2ImagePredictor returning a deterministic mask."""

    def __init__(self, raw_mask: np.ndarray) -> None:
        self._raw_mask = raw_mask
        self.last_image = None
        self.last_predict_kwargs = None

    def set_image(self, image: np.ndarray) -> None:
        self.last_image = image

    def predict(self, **kwargs):
        self.last_predict_kwargs = kwargs
        masks = np.expand_dims(self._raw_mask, axis=0)
        scores = np.array([0.98], dtype=np.float32)
        logits = np.zeros_like(masks, dtype=np.float32)
        return masks, scores, logits


class TestAircraftSegmenter(unittest.TestCase):
    """Tests for AircraftSegmenter, postprocessing, and visualization."""

    def test_segment_returns_binary_uint8_mask_with_matching_shape(self) -> None:
        height, width = 64, 80
        crop = np.full((height, width, 3), 120, dtype=np.uint8)

        raw_mask = np.zeros((height, width), dtype=np.float32)
        raw_mask[16:48, 20:60] = 1.0  # Main aircraft component (32x40 = 1280 px)
        raw_mask[2:5, 2:5] = 1.0  # Small noise component (3x3 = 9 px)

        predictor = _DummyPredictor(raw_mask)
        segmenter = AircraftSegmenter(
            device="cpu",
            padding_ratio=0.1,
            use_center_point=True,
            min_mask_area=50,
            keep_largest=True,
            predictor=predictor,
        )

        mask = segmenter.segment(crop, apply_postprocessing=True)

        self.assertEqual(mask.shape, (height, width))
        self.assertEqual(mask.dtype, np.uint8)
        self.assertTrue(set(np.unique(mask)).issubset({0, 255}))
        self.assertEqual(int(mask[30, 40]), 255)
        self.assertEqual(int(mask[3, 3]), 0)

        # Verify prompts passed to SAM2ImagePredictor
        kwargs = predictor.last_predict_kwargs
        self.assertIsNotNone(kwargs["box"])
        self.assertEqual(kwargs["box"].shape, (1, 4))
        np.testing.assert_allclose(
            kwargs["point_coords"], [[width / 2.0, height / 2.0]], rtol=1e-5
        )
        np.testing.assert_array_equal(kwargs["point_labels"], [1])

    def test_segment_folder_saves_binary_pngs_with_preserved_names(self) -> None:
        height, width = 48, 48
        raw_mask = np.zeros((height, width), dtype=bool)
        raw_mask[10:38, 10:38] = True

        predictor = _DummyPredictor(raw_mask)
        segmenter = AircraftSegmenter(device="cpu", predictor=predictor)

        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            input_dir = tmp_path / "crops"
            output_dir = tmp_path / "masks"
            input_dir.mkdir()

            crop_names = ["crop_001.jpg", "crop_002.png"]
            for name in crop_names:
                img = Image.new("RGB", (width, height), color=(100, 120, 140))
                img.save(input_dir / name)

            saved_paths = segmenter.segment_folder(input_dir, output_dir)

            self.assertEqual(len(saved_paths), 2)
            self.assertEqual(
                [p.name for p in saved_paths], ["crop_001.png", "crop_002.png"]
            )

            for mask_path in saved_paths:
                self.assertTrue(mask_path.is_file())
                with Image.open(mask_path) as saved_img:
                    self.assertEqual(saved_img.mode, "L")
                    self.assertEqual(saved_img.size, (width, height))
                    arr = np.asarray(saved_img)
                    self.assertEqual(arr.dtype, np.uint8)
                    self.assertTrue(set(np.unique(arr)).issubset({0, 255}))

    @patch("aircraft_segmenter.segmenter.torch.cuda.is_available", return_value=False)
    def test_cuda_falls_back_to_cpu_when_unavailable(
        self, _mock_cuda: MagicMock
    ) -> None:
        raw_mask = np.zeros((32, 32), dtype=np.uint8)
        segmenter = AircraftSegmenter(
            device="cuda", predictor=_DummyPredictor(raw_mask)
        )
        self.assertEqual(segmenter.device.type, "cpu")

    def test_clean_mask_handles_empty_mask(self) -> None:
        empty = np.zeros((32, 32), dtype=np.uint8)
        cleaned = clean_mask(empty, min_area=50, keep_largest=True)
        self.assertEqual(cleaned.shape, (32, 32))
        self.assertEqual(cleaned.dtype, np.uint8)
        self.assertEqual(int(cleaned.sum()), 0)

    def test_visualization_overlay_and_grid(self) -> None:
        img = np.full((32, 32, 3), 100, dtype=np.uint8)
        mask = np.zeros((32, 32), dtype=np.uint8)
        mask[8:24, 8:24] = 255

        blended = overlay_mask(img, mask, color=(0, 255, 0), alpha=0.5)
        self.assertEqual(blended.shape, (32, 32, 3))
        self.assertEqual(blended.dtype, np.uint8)

        with tempfile.TemporaryDirectory() as tmp_dir:
            grid_path = Path(tmp_dir) / "grid.png"
            fig = plot_segmentation_grid(
                [(img, mask)],
                titles=["sample_1"],
                cols=1,
                save_path=grid_path,
                show=False,
            )
            self.assertTrue(grid_path.is_file())
            matplotlib.pyplot.close(fig)


if __name__ == "__main__":
    unittest.main()
