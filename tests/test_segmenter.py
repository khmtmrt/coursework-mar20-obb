"""Unit tests for the aircraft_segmenter package using a mocked SAM2 predictor."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

from aircraft_segmenter import (
    AircraftSegmenter,
    apply_sharpening,
    clean_mask,
    enhance_global_contrast,
    enhance_saturation,
    overlay_mask,
    plot_segmentation_grid,
    remove_shadow_lab,
    save_segmentation_dataset,
    sharpen_clahe_unsharp,
    sharpen_kernel,
    sharpen_unsharp_mask,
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

    def test_segment_crops_uses_exact_bbox_prompt_and_returns_metadata(self) -> None:
        height, width = 60, 80
        crop_img = np.full((height, width, 3), 150, dtype=np.uint8)
        raw_mask = np.zeros((height, width), dtype=np.uint8)
        raw_mask[10:50, 12:68] = 1

        predictor = _DummyPredictor(raw_mask)
        segmenter = AircraftSegmenter(
            device="cpu",
            use_center_point=True,
            predictor=predictor,
        )

        crops = [
            {
                "crop_id": "125_aircraft_001",
                "original_image": "125.jpg",
                "image": crop_img,
                "bbox": [10, 8, 70, 52],
                "original_bbox": [110, 208, 170, 252],
                "crop_coordinates": [100, 200, 180, 260],
                "confidence": 0.91,
                "label": "airplane",
            }
        ]

        results = segmenter.segment_crops(crops)

        self.assertEqual(len(results), 1)
        res = results[0]
        self.assertEqual(res["crop_id"], "125_aircraft_001")
        self.assertEqual(res["mask"].shape, (height, width))
        self.assertEqual(res["mask"].dtype, np.uint8)
        self.assertTrue(set(np.unique(res["mask"])).issubset({0, 255}))
        self.assertAlmostEqual(res["mask_score"], 0.98, places=5)

        kwargs = predictor.last_predict_kwargs
        np.testing.assert_allclose(kwargs["box"], [[10.0, 8.0, 70.0, 52.0]])
        np.testing.assert_allclose(kwargs["point_coords"], [[40.0, 30.0]])
        np.testing.assert_array_equal(kwargs["point_labels"], [1])

    def test_save_segmentation_dataset_writes_crops_masks_and_json(self) -> None:
        height, width = 40, 50
        crop_img = np.full((height, width, 3), 90, dtype=np.uint8)
        raw_mask = np.zeros((height, width), dtype=np.uint8)
        raw_mask[5:35, 10:40] = 1

        segmenter = AircraftSegmenter(
            device="cpu", predictor=_DummyPredictor(raw_mask)
        )
        crops = [
            {
                "crop_id": "img1_aircraft_001",
                "original_image": "img1.jpg",
                "image": crop_img,
                "bbox": [5, 5, 45, 35],
                "original_bbox": [105, 105, 145, 135],
                "crop_coordinates": [100, 100, 150, 140],
                "confidence": 0.87,
                "label": "aircraft",
            }
        ]
        results = segmenter.segment_crops(crops)

        with tempfile.TemporaryDirectory() as tmp_dir:
            out_dir = Path(tmp_dir)
            metadata_path = save_segmentation_dataset(results, out_dir)

            self.assertEqual(metadata_path, out_dir / "metadata.json")
            self.assertTrue(metadata_path.is_file())

            saved_crop = out_dir / "crops" / "img1_aircraft_001.png"
            saved_mask = out_dir / "masks" / "img1_aircraft_001.png"
            self.assertTrue(saved_crop.is_file())
            self.assertTrue(saved_mask.is_file())

            with Image.open(saved_crop) as c_img:
                self.assertEqual(c_img.mode, "RGB")
                self.assertEqual(c_img.size, (width, height))
            with Image.open(saved_mask) as m_img:
                self.assertEqual(m_img.mode, "L")
                self.assertEqual(m_img.size, (width, height))
                m_arr = np.asarray(m_img)
                self.assertTrue(set(np.unique(m_arr)).issubset({0, 255}))

            with metadata_path.open("r", encoding="utf-8") as f:
                records = json.load(f)

            self.assertEqual(len(records), 1)
            rec = records[0]
            self.assertNotIn("image", rec)
            self.assertNotIn("mask", rec)
            self.assertEqual(rec["crop_id"], "img1_aircraft_001")
            self.assertEqual(rec["original_image"], "img1.jpg")
            self.assertEqual(rec["bbox"], [5, 5, 45, 35])
            self.assertEqual(rec["original_bbox"], [105, 105, 145, 135])
            self.assertEqual(rec["crop_coordinates"], [100, 100, 150, 140])
            self.assertEqual(rec["confidence"], 0.87)
            self.assertEqual(rec["label"], "aircraft")
            self.assertEqual(rec["crop_path"], "crops/img1_aircraft_001.png")
            self.assertEqual(rec["mask_path"], "masks/img1_aircraft_001.png")
            self.assertAlmostEqual(rec["mask_score"], 0.98, places=5)

    def test_remove_shadow_lab_removes_dark_cast_shadow(self) -> None:
        height, width = 80, 80
        rgb_img = np.full((height, width, 3), 128, dtype=np.uint8)
        rgb_img[10:45, 15:65] = 200  # bright aircraft
        rgb_img[45:65, 15:65] = 25   # dark cast shadow

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[10:65, 15:65] = 255

        refined = remove_shadow_lab(rgb_img, mask)
        self.assertEqual(refined.dtype, np.uint8)
        self.assertTrue(np.all(refined[12:43, 17:63] == 255))
        self.assertTrue(np.all(refined[47:63, 17:63] == 0))

        raw_mask = (mask > 0).astype(np.uint8)
        seg_with_shadow_removal = AircraftSegmenter(
            device="cpu",
            remove_shadows=True,
            predictor=_DummyPredictor(raw_mask),
        )
        seg_without_shadow_removal = AircraftSegmenter(
            device="cpu",
            remove_shadows=False,
            predictor=_DummyPredictor(raw_mask),
        )
        out_removed = seg_with_shadow_removal.segment(rgb_img)
        out_kept = seg_without_shadow_removal.segment(rgb_img)
        self.assertTrue(np.all(out_removed[47:63, 17:63] == 0))
        self.assertTrue(np.all(out_kept[47:63, 17:63] == 255))

    def test_remove_shadow_lab_preserves_uniformly_dark_aircraft(self) -> None:
        height, width = 80, 80
        rgb_img = np.full((height, width, 3), 140, dtype=np.uint8)
        rgb_img[15:65, 15:65] = 45  # uniformly dark aircraft

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[15:65, 15:65] = 255

        refined = remove_shadow_lab(rgb_img, mask)
        np.testing.assert_array_equal(refined, mask)

    def test_remove_shadow_lab_fallback_when_over_trimmed(self) -> None:
        height, width = 80, 80
        rgb_img = np.full((height, width, 3), 128, dtype=np.uint8)
        rgb_img[10:47, 10:70] = 20   # ~61.7% dark (> 55% removal threshold)
        rgb_img[47:70, 10:70] = 200  # ~38.3% bright

        mask = np.zeros((height, width), dtype=np.uint8)
        mask[10:70, 10:70] = 255

        refined = remove_shadow_lab(rgb_img, mask)
        np.testing.assert_array_equal(refined, mask)

    def test_sharpening_methods_preserve_shape_dtype_and_increase_laplacian_var(
        self,
    ) -> None:
        base = np.full((64, 80, 3), 80, dtype=np.uint8)
        base[16:48, 20:60] = 200
        base[24:40, 30:50] = 120
        blurred = cv2.GaussianBlur(base, (7, 7), sigmaX=2.0)

        base_var = float(
            cv2.Laplacian(
                cv2.cvtColor(blurred, cv2.COLOR_RGB2GRAY), cv2.CV_64F
            ).var()
        )

        methods = [
            ("unsharp_mask", sharpen_unsharp_mask(blurred)),
            ("kernel", sharpen_kernel(blurred)),
            ("clahe_unsharp", sharpen_clahe_unsharp(blurred)),
        ]
        for name, out in methods:
            with self.subTest(method=name):
                self.assertEqual(out.shape, blurred.shape)
                self.assertEqual(out.dtype, np.uint8)
                out_var = float(
                    cv2.Laplacian(
                        cv2.cvtColor(out, cv2.COLOR_RGB2GRAY), cv2.CV_64F
                    ).var()
                )
                self.assertGreater(out_var, base_var)

                dispatched = apply_sharpening(blurred, method=name)
                np.testing.assert_array_equal(dispatched, out)

    def test_apply_sharpening_none_and_invalid_method(self) -> None:
        img = np.full((32, 32, 3), 120, dtype=np.uint8)
        img[8:24, 8:24] = 210

        unchanged = apply_sharpening(img, method=None)
        np.testing.assert_array_equal(unchanged, img)
        self.assertIsNot(unchanged, img)

        with self.assertRaises(ValueError):
            apply_sharpening(img, method="unknown_method")

    def test_segmenter_with_sharpen_method_passes_sharpened_copy_to_predictor(
        self,
    ) -> None:
        height, width = 64, 80
        base = np.full((height, width, 3), 90, dtype=np.uint8)
        base[16:48, 20:60] = 200
        blurred = cv2.GaussianBlur(base, (7, 7), sigmaX=2.0)
        original_copy = blurred.copy()

        raw_mask = np.zeros((height, width), dtype=np.uint8)
        raw_mask[16:48, 20:60] = 1

        predictor = _DummyPredictor(raw_mask)
        segmenter = AircraftSegmenter(
            device="cpu",
            sharpen_method="unsharp_mask",
            sharpen_kwargs={"sigma": 1.0, "amount": 1.5},
            predictor=predictor,
        )

        crops = [
            {
                "crop_id": "test_aircraft_001",
                "original_image": "test.jpg",
                "image": blurred,
                "bbox": [10, 10, 70, 54],
                "original_bbox": [10, 10, 70, 54],
                "crop_coordinates": [0, 0, width, height],
                "confidence": 0.95,
                "label": "aircraft",
            }
        ]

        results = segmenter.segment_crops(crops)

        self.assertEqual(len(results), 1)
        np.testing.assert_array_equal(results[0]["image"], original_copy)
        np.testing.assert_array_equal(blurred, original_copy)

        expected_sharpened = apply_sharpening(
            original_copy, method="unsharp_mask", sigma=1.0, amount=1.5
        )
        np.testing.assert_array_equal(predictor.last_image, expected_sharpened)
        self.assertFalse(np.array_equal(predictor.last_image, original_copy))

    def test_enhance_global_contrast_and_saturation_boost(self) -> None:
        img = np.full((32, 32, 3), 100, dtype=np.uint8)
        img[8:24, 8:24] = [180, 120, 80]

        contrast_out = enhance_global_contrast(img, alpha=1.25, beta=-15)
        self.assertEqual(contrast_out.shape, img.shape)
        self.assertEqual(contrast_out.dtype, np.uint8)
        np.testing.assert_array_equal(
            apply_sharpening(img, method="global_contrast"), contrast_out
        )
        self.assertFalse(np.array_equal(contrast_out, img))

        sat_out = enhance_saturation(img, scale=1.4)
        self.assertEqual(sat_out.shape, img.shape)
        self.assertEqual(sat_out.dtype, np.uint8)
        np.testing.assert_array_equal(
            apply_sharpening(img, method="saturation_boost"), sat_out
        )
        self.assertFalse(np.array_equal(sat_out, img))

        raw_mask = np.zeros((32, 32), dtype=np.uint8)
        raw_mask[8:24, 8:24] = 1
        for method_name, expected in [
            ("global_contrast", contrast_out),
            ("saturation_boost", sat_out),
        ]:
            with self.subTest(method=method_name):
                predictor = _DummyPredictor(raw_mask)
                seg = AircraftSegmenter(
                    device="cpu",
                    sharpen_method=method_name,
                    predictor=predictor,
                )
                seg.segment(img)
                np.testing.assert_array_equal(predictor.last_image, expected)


if __name__ == "__main__":
    unittest.main()
