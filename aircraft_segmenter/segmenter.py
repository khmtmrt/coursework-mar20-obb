"""SAM2-based aircraft segmentation for cropped satellite images."""

import json
from pathlib import Path
from typing import Any, Optional, Sequence, Union

import numpy as np
import torch
from PIL import Image

from aircraft_segmenter.postprocessing import clean_mask, remove_shadow_lab
from aircraft_segmenter.preprocessing import (
    SUPPORTED_SHARPEN_METHODS,
    apply_sharpening,
)


class AircraftSegmenter:
    """
    Aircraft segmenter powered by Meta's SAM2 (SAM2ImagePredictor).

    Segments an aircraft inside an image crop using a bounding-box prompt
    covering the crop (with optional padding inset) and an optional center
    point prompt. Outputs binary uint8 masks (0 = background, 255 = aircraft).
    """

    def __init__(
        self,
        checkpoint_path: Optional[Union[str, Path]] = None,
        model_cfg: str = "configs/sam2.1/sam2.1_hiera_s.yaml",
        model_id: Optional[str] = None,
        device: str = "auto",
        padding_ratio: float = 0.0,
        use_center_point: bool = False,
        min_mask_area: int = 50,
        keep_largest: bool = True,
        remove_shadows: bool = True,
        sharpen_method: Optional[str] = None,
        sharpen_kwargs: Optional[dict[str, Any]] = None,
        predictor: Optional[Any] = None,
    ) -> None:
        """
        Initialize the SAM2 aircraft segmenter.

        Args:
            checkpoint_path: Path to a local SAM2 checkpoint (.pt).
            model_cfg: SAM2 model config name or path when loading from checkpoint.
            model_id: Hugging Face model ID for ``SAM2ImagePredictor.from_pretrained``.
            device: Target device ("auto", "cuda", or "cpu"). Falls back to CPU
                automatically if CUDA is unavailable.
            padding_ratio: Fractional inset from crop edges for the box prompt
                (must be in [0.0, 0.45]).
            use_center_point: Whether to include a positive foreground point
                prompt at the center of the crop.
            min_mask_area: Minimum connected component area for postprocessing.
            keep_largest: Whether postprocessing keeps only the largest component.
            remove_shadows: Whether postprocessing removes dark cast shadows via
                LAB lightness gating.
            sharpen_method: Optional image sharpening method applied to a copy
                of the crop before SAM2 encoding (``None``, ``"unsharp_mask"``,
                ``"kernel"``, or ``"clahe_unsharp"``).
            sharpen_kwargs: Optional keyword arguments passed to the selected
                sharpening function.
            predictor: Optional pre-initialized ``SAM2ImagePredictor`` instance
                (useful for dependency injection and testing).
        """
        if not 0.0 <= padding_ratio < 0.45:
            raise ValueError("padding_ratio must be in [0.0, 0.45).")
        if min_mask_area < 0:
            raise ValueError("min_mask_area must be non-negative.")
        if (
            sharpen_method is not None
            and sharpen_method not in SUPPORTED_SHARPEN_METHODS
        ):
            raise ValueError(
                f"Unknown sharpening method '{sharpen_method}'. "
                f"Expected None or one of {SUPPORTED_SHARPEN_METHODS}."
            )

        self.device = self._select_device(device)
        self.padding_ratio = padding_ratio
        self.use_center_point = use_center_point
        self.min_mask_area = min_mask_area
        self.keep_largest = keep_largest
        self.remove_shadows = remove_shadows
        self.sharpen_method = sharpen_method
        self.sharpen_kwargs: dict[str, Any] = (
            dict(sharpen_kwargs) if sharpen_kwargs is not None else {}
        )

        if predictor is not None:
            self.predictor = predictor
        else:
            self.predictor = self._load_predictor(
                checkpoint_path=checkpoint_path,
                model_cfg=model_cfg,
                model_id=model_id,
            )

    @staticmethod
    def _select_device(device: str) -> torch.device:
        """Select CUDA when available, otherwise fall back to CPU."""
        if device in ("auto", "cuda"):
            if torch.cuda.is_available():
                return torch.device("cuda")
            return torch.device("cpu")

        if device == "cpu":
            return torch.device("cpu")

        raise ValueError(
            f"Unsupported device '{device}'. Expected 'auto', 'cuda', or 'cpu'."
        )

    def _load_predictor(
        self,
        checkpoint_path: Optional[Union[str, Path]],
        model_cfg: str,
        model_id: Optional[str],
    ) -> Any:
        """Load SAM2ImagePredictor from a local checkpoint or Hugging Face."""
        try:
            from sam2.build_sam import build_sam2
            from sam2.sam2_image_predictor import SAM2ImagePredictor
        except ImportError as exc:
            raise ImportError(
                "The 'sam2' package is required to load SAM2 models. "
                "Install it before running inference."
            ) from exc

        if checkpoint_path is not None:
            sam2_model = build_sam2(
                model_cfg,
                str(checkpoint_path),
                device=str(self.device),
            )
            return SAM2ImagePredictor(sam2_model)

        resolved_model_id = model_id or "facebook/sam2.1-hiera-small"
        return SAM2ImagePredictor.from_pretrained(
            resolved_model_id,
            device=str(self.device),
        )

    @staticmethod
    def _prepare_image(
        image: Union[str, Path, Image.Image, np.ndarray],
    ) -> np.ndarray:
        """Convert an image path, PIL Image, or NumPy array into RGB uint8 HWC."""
        if isinstance(image, (str, Path)):
            with Image.open(image) as img:
                return np.array(img.convert("RGB"), dtype=np.uint8)

        if isinstance(image, Image.Image):
            return np.array(image.convert("RGB"), dtype=np.uint8)

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                pil_img = Image.fromarray(image).convert("RGB")
                return np.asarray(pil_img, dtype=np.uint8)
            if image.ndim == 3 and image.shape[2] in (1, 3, 4):
                if image.shape[2] == 1:
                    pil_img = Image.fromarray(image[:, :, 0]).convert("RGB")
                    return np.asarray(pil_img, dtype=np.uint8)
                if image.shape[2] == 4:
                    pil_img = Image.fromarray(image).convert("RGB")
                    return np.asarray(pil_img, dtype=np.uint8)
                return image.astype(np.uint8, copy=False)
            raise ValueError(
                "NumPy image must have 2 dimensions or 3 dimensions with 1, 3, or 4 channels."
            )

        raise TypeError(
            "Image must be a file path, PIL Image, or NumPy array."
        )

    def _build_prompts(
        self,
        width: int,
        height: int,
        box: Optional[Sequence[float]] = None,
    ) -> tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """Build box and optional center point prompts for the crop."""
        if box is not None:
            if len(box) != 4:
                raise ValueError(
                    f"Expected 4 coordinates in box, got {len(box)}."
                )
            x_min, y_min, x_max, y_max = [float(v) for v in box]
        else:
            dx = width * self.padding_ratio
            dy = height * self.padding_ratio

            x_min = max(0.0, dx)
            y_min = max(0.0, dy)
            x_max = max(x_min + 1.0, width - dx)
            y_max = max(y_min + 1.0, height - dy)

        box_arr = np.array([x_min, y_min, x_max, y_max], dtype=np.float32)

        if not self.use_center_point:
            return box_arr, None, None

        center_x = (x_min + x_max) / 2.0
        center_y = (y_min + y_max) / 2.0
        point_coords = np.array([[center_x, center_y]], dtype=np.float32)
        point_labels = np.array([1], dtype=np.int32)
        return box_arr, point_coords, point_labels

    def _predict_mask(
        self,
        rgb_image: np.ndarray,
        box: Optional[Sequence[float]] = None,
        apply_postprocessing: bool = True,
    ) -> tuple[np.ndarray, float]:
        """Run SAM2 prediction on an RGB array and return (binary_mask, score)."""
        height, width = rgb_image.shape[:2]
        box_arr, point_coords, point_labels = self._build_prompts(
            width, height, box=box
        )

        predictor_image = (
            apply_sharpening(
                rgb_image.copy(),
                method=self.sharpen_method,
                **self.sharpen_kwargs,
            )
            if self.sharpen_method is not None
            else rgb_image
        )

        with torch.inference_mode():
            self.predictor.set_image(predictor_image)
            masks, scores, _ = self.predictor.predict(
                point_coords=point_coords,
                point_labels=point_labels,
                box=box_arr[None, :],
                multimask_output=False,
            )

        best_idx = int(np.argmax(scores)) if len(scores) > 1 else 0
        best_score = float(scores[best_idx])
        raw_mask = np.squeeze(masks[best_idx])
        binary_mask = np.where(raw_mask > 0, 255, 0).astype(np.uint8)

        if apply_postprocessing:
            if self.remove_shadows:
                binary_mask = remove_shadow_lab(
                    rgb_image,
                    binary_mask,
                    min_area=self.min_mask_area,
                    keep_largest=self.keep_largest,
                )
            binary_mask = clean_mask(
                binary_mask,
                min_area=self.min_mask_area,
                keep_largest=self.keep_largest,
            )

        return binary_mask, best_score

    def segment(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
        box: Optional[Sequence[float]] = None,
        apply_postprocessing: bool = True,
    ) -> np.ndarray:
        """
        Segment an aircraft in a single crop image.

        Args:
            image: Input crop (path, PIL Image, or NumPy array).
            box: Optional crop-relative bounding box ``[x_min, y_min, x_max, y_max]``.
                If omitted, uses the full crop inset by ``padding_ratio``.
            apply_postprocessing: Whether to clean the raw predicted mask.

        Returns:
            Binary uint8 mask of shape (H, W) with values 0 and 255.
        """
        rgb_image = self._prepare_image(image)
        mask, _ = self._predict_mask(
            rgb_image,
            box=box,
            apply_postprocessing=apply_postprocessing,
        )
        return mask

    def segment_crops(
        self,
        crops: Sequence[dict[str, Any]],
        apply_postprocessing: bool = True,
    ) -> list[dict[str, Any]]:
        """
        Segment a list of crop dictionaries from ``AircraftExtractionPipeline``.

        Each item must contain ``"image"`` (RGB NumPy array or PIL Image) and
        ``"bbox"`` (crop-relative ``[x_min, y_min, x_max, y_max]``).

        Args:
            crops: Sequence of crop dictionaries produced by Stage 1.
            apply_postprocessing: Whether to clean each predicted mask.

        Returns:
            List of updated crop dictionaries with ``"mask"`` (binary uint8
            array, 0/255) and ``"mask_score"`` (float) added.
        """
        results: list[dict[str, Any]] = []
        for item in crops:
            rgb_image = self._prepare_image(item["image"])
            mask, score = self._predict_mask(
                rgb_image,
                box=item.get("bbox"),
                apply_postprocessing=apply_postprocessing,
            )
            updated = dict(item)
            updated["mask"] = mask
            updated["mask_score"] = score
            results.append(updated)

        return results

    def segment_folder(
        self,
        input_dir: Union[str, Path],
        output_dir: Union[str, Path],
        extensions: tuple[str, ...] = (
            ".png",
            ".jpg",
            ".jpeg",
            ".bmp",
            ".tif",
            ".tiff",
        ),
        apply_postprocessing: bool = True,
    ) -> list[Path]:
        """
        Batch-segment all crop images in ``input_dir`` and save PNG masks.

        Args:
            input_dir: Directory containing crop images.
            output_dir: Directory where binary PNG masks will be written.
            extensions: Allowed image file extensions (case-insensitive).
            apply_postprocessing: Whether to clean each predicted mask.

        Returns:
            List of paths to the saved binary PNG mask files.
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)

        if not input_path.is_dir():
            raise FileNotFoundError(f"Input directory not found: {input_path}")

        output_path.mkdir(parents=True, exist_ok=True)
        allowed_exts = {ext.lower() for ext in extensions}

        image_files = sorted(
            p
            for p in input_path.iterdir()
            if p.is_file() and p.suffix.lower() in allowed_exts
        )

        saved_paths: list[Path] = []
        for img_file in image_files:
            mask = self.segment(
                img_file, apply_postprocessing=apply_postprocessing
            )
            mask_path = output_path / f"{img_file.stem}.png"
            Image.fromarray(mask, mode="L").save(mask_path)
            saved_paths.append(mask_path)

        return saved_paths


def save_segmentation_dataset(
    results: Sequence[dict[str, Any]],
    output_dir: Union[str, Path],
) -> Path:
    """
    Save segmented crops, binary PNG masks, and metadata JSON to disk.

    Args:
        results: Sequence of crop dictionaries returned by ``segment_crops``.
        output_dir: Target dataset directory.

    Returns:
        Path to the saved ``metadata.json`` file.
    """
    out_path = Path(output_dir)
    crops_dir = out_path / "crops"
    masks_dir = out_path / "masks"
    crops_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)

    metadata_records: list[dict[str, Any]] = []
    for item in results:
        crop_id = str(item["crop_id"])
        crop_rel = f"crops/{crop_id}.png"
        mask_rel = f"masks/{crop_id}.png"

        rgb_image = AircraftSegmenter._prepare_image(item["image"])
        Image.fromarray(rgb_image, mode="RGB").save(out_path / crop_rel)

        mask = np.asarray(item["mask"], dtype=np.uint8)
        Image.fromarray(mask, mode="L").save(out_path / mask_rel)

        record = {
            key: value
            for key, value in item.items()
            if key not in ("image", "mask")
        }
        record["crop_path"] = crop_rel
        record["mask_path"] = mask_rel
        if "mask_score" in record:
            record["mask_score"] = float(record["mask_score"])

        metadata_records.append(record)

    metadata_path = out_path / "metadata.json"
    with metadata_path.open("w", encoding="utf-8") as f:
        json.dump(metadata_records, f, indent=2, ensure_ascii=False)

    return metadata_path
