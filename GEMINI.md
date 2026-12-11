# Project Rules — Stage 2: Aircraft Segmentation (SAM2)

- **Do NOT modify** existing directories: `aircraft_extractor/`, `EDA/`, and `MAR20/`.
- **Write all new code** inside the `aircraft_segmenter/` package (and corresponding tests in `tests/`).
- **Segmentation model**: Use `SAM2ImagePredictor` with a box prompt covering the full crop (or accounting for crop padding) and an optional center point prompt.
- **Shadow removal postprocessing**: Adaptive LAB `L`-channel shadow removal (`detect_shadow_in_mask_lab` / `remove_shadow_lab` in `aircraft_segmenter/postprocessing.py`) is enabled by default via `remove_shadows=True` in `AircraftSegmenter`, with contrast/bimodality gating and fallback to the original mask when >55% of area would be removed.
- **Optional preprocessing**: `aircraft_segmenter/preprocessing.py` provides optional sharpening (`"unsharp_mask"`, `"kernel"`, `"clahe_unsharp"`) and contrast/color enhancement (`"global_contrast"`, `"saturation_boost"`) via `sharpen_method` in `AircraftSegmenter` (default `None`), evaluated in `notebooks/sharpening_experiment.ipynb`.
- **Mask output format**: Save binary masks as PNG files (`uint8`, `0` = background, `255` = aircraft), preserving the original crop filenames.
- **Device handling**: Support GPU (`cuda`) execution with automatic fallback to `cpu`.
- **Language convention**: Write chat explanations in Ukrainian; write all code, docstrings, and comments in English.

## Stage 1 → Stage 2 Data Contract (`aircraft_extractor` → `aircraft_segmenter`)

`AircraftExtractionPipeline.process_image(...)` and `AircraftCropExtractor.extract_crops(...)` return a `list[dict]` in memory, where each dictionary represents one aircraft crop:
- `crop_id` (`str`): Unique identifier (e.g., `<image_stem>_aircraft_001`).
- `image` (`np.ndarray`): RGB crop image of shape `(H, W, 3)`, `uint8`.
- `bbox` (`list[int | float]`): Crop-relative bounding box `[x_min, y_min, x_max, y_max]` accounting for crop padding.
- `original_image` (`str`): Source image filename.
- `original_bbox` (`list[int | float]`): Bounding box in original image coordinates.
- `crop_coordinates` (`list[int | float]`): Crop region `[crop_x_min, crop_y_min, crop_x_max, crop_y_max]` in the original image.
- `confidence` (`float`): Grounding DINO detection confidence.
- `label` (`str`): Detection label.

`AircraftSegmenter.segment_crops(...)` consumes this `list[dict]`, uses `item["bbox"]` as the SAM2 box prompt, and appends `mask` (`uint8` `0`/`255`) and `mask_score` (`float`). `save_segmentation_dataset(...)` persists `crops/<crop_id>.png`, `masks/<crop_id>.png`, and `metadata.json`.
