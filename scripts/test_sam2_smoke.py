"""Smoke test for AircraftSegmenter on CPU using MAR20 aircraft crops."""

import time
import xml.etree.ElementTree as ET
from pathlib import Path

import matplotlib
import numpy as np
from PIL import Image

matplotlib.use("Agg")

from aircraft_segmenter import AircraftSegmenter, plot_comparison_grid


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MAR20_IMAGES_DIR = PROJECT_ROOT / "MAR20" / "JPEGImages"
MAR20_ANNOTATIONS_DIR = (
    PROJECT_ROOT / "MAR20" / "Annotations" / "Horizontal Bounding Boxes"
)
TMP_DIR = PROJECT_ROOT / "tmp_sam2_test"
CROPS_DIR = TMP_DIR / "crops"
MASKS_DIR = TMP_DIR / "masks"
VISUAL_CHECK_PATH = TMP_DIR / "visual_check.png"


def extract_sample_crops(num_crops: int = 5, pad_ratio: float = 0.15) -> list[Path]:
    """Extract ``num_crops`` aircraft crops from MAR20 HBB annotations."""
    CROPS_DIR.mkdir(parents=True, exist_ok=True)
    crop_paths: list[Path] = []

    image_files = sorted(MAR20_IMAGES_DIR.glob("*.jpg"))
    for img_path in image_files:
        if len(crop_paths) >= num_crops:
            break

        xml_path = MAR20_ANNOTATIONS_DIR / f"{img_path.stem}.xml"
        if not xml_path.is_file():
            continue

        tree = ET.parse(xml_path)
        root = tree.getroot()
        obj = root.find("object")
        if obj is None:
            continue

        bndbox = obj.find("bndbox")
        if bndbox is None:
            continue

        xmin = int(float(bndbox.findtext("xmin", "0")))
        ymin = int(float(bndbox.findtext("ymin", "0")))
        xmax = int(float(bndbox.findtext("xmax", "0")))
        ymax = int(float(bndbox.findtext("ymax", "0")))

        with Image.open(img_path) as img:
            rgb = img.convert("RGB")
            w, h = rgb.size
            box_w = xmax - xmin
            box_h = ymax - ymin
            pad_x = int(box_w * pad_ratio)
            pad_y = int(box_h * pad_ratio)

            cx1 = max(0, xmin - pad_x)
            cy1 = max(0, ymin - pad_y)
            cx2 = min(w, xmax + pad_x)
            cy2 = min(h, ymax + pad_y)

            crop = rgb.crop((cx1, cy1, cx2, cy2))
            out_path = CROPS_DIR / f"{img_path.stem}_crop.png"
            crop.save(out_path)
            crop_paths.append(out_path)

    if len(crop_paths) < num_crops:
        raise RuntimeError(
            f"Expected {num_crops} crops from MAR20, found only {len(crop_paths)}."
        )

    return crop_paths


def main() -> None:
    print("Extracting 5 sample aircraft crops from MAR20...")
    crop_paths = extract_sample_crops(num_crops=5)
    print(f"Saved crops to: {CROPS_DIR}")

    checkpoint_path = TMP_DIR / "sam2.1_hiera_tiny.pt"
    print(f"Loading AircraftSegmenter from {checkpoint_path} on CPU...")
    t_load_start = time.perf_counter()
    segmenter = AircraftSegmenter(
        checkpoint_path=checkpoint_path,
        model_cfg="configs/sam2.1/sam2.1_hiera_t.yaml",
        device="cpu",
        padding_ratio=0.05,
        use_center_point=True,
    )
    t_load = time.perf_counter() - t_load_start
    print(f"Model loaded in {t_load:.2f}s")

    print("Running inference on crops...")
    t_inf_start = time.perf_counter()
    mask_paths = segmenter.segment_folder(CROPS_DIR, MASKS_DIR)
    t_inf_total = time.perf_counter() - t_inf_start
    avg_time = t_inf_total / len(mask_paths)
    print(
        f"Segmented {len(mask_paths)} crops in {t_inf_total:.2f}s "
        f"(avg {avg_time:.2f}s / crop)"
    )

    samples = []
    titles = []
    for crop_path in crop_paths:
        mask_path = MASKS_DIR / f"{crop_path.stem}.png"
        mask_arr = np.asarray(Image.open(mask_path), dtype=np.uint8)
        samples.append((crop_path, mask_arr))
        titles.append(crop_path.stem)

    plot_comparison_grid(
        samples=samples,
        titles=titles,
        save_path=VISUAL_CHECK_PATH,
        show=False,
    )
    print(f"Saved visual check grid to: {VISUAL_CHECK_PATH}")


if __name__ == "__main__":
    main()
