# Project Rules — Stage 2: Aircraft Segmentation (SAM2)

- **Do NOT modify** existing directories: `aircraft_extractor/`, `EDA/`, and `MAR20/`.
- **Write all new code** inside the `aircraft_segmenter/` package (and corresponding tests in `tests/`).
- **Segmentation model**: Use `SAM2ImagePredictor` with a box prompt covering the full crop (or accounting for crop padding) and an optional center point prompt.
- **Mask output format**: Save binary masks as PNG files (`uint8`, `0` = background, `255` = aircraft), preserving the original crop filenames.
- **Device handling**: Support GPU (`cuda`) execution with automatic fallback to `cpu`.
- **Language convention**: Write chat explanations in Ukrainian; write all code, docstrings, and comments in English.
