"""Prepare the MAR20 dataset in Ultralytics YOLO OBB format.

Splits all MAR20 images into train (80%), val (10%), and test (10%) with a fixed
random seed (42), ensuring designated control images are placed in the test split.
Converts MAR20 oriented bounding box XML annotations (<robndbox>) into normalized
YOLO OBB labels (all A1-A20 classes merged into class 0: aircraft), writes
data.yaml, and packages the dataset into tmp_sam2_test/mar20_yolo_obb.zip.
"""

from __future__ import annotations

import argparse
import math
import random
import shutil
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from typing import Iterable, Sequence

from PIL import Image

CONTROL_IMAGE_NAMES: tuple[str, ...] = (
    "1.jpg",
    "10.jpg",
    "100.jpg",
    "1000.jpg",
    "1001.jpg",
)

CORNER_TAGS: tuple[tuple[str, str], ...] = (
    ("x_left_top", "y_left_top"),
    ("x_right_top", "y_right_top"),
    ("x_right_bottom", "y_right_bottom"),
    ("x_left_bottom", "y_left_bottom"),
)


def _clamp01(value: float) -> float:
    """Clamp a floating-point coordinate to the closed interval [0.0, 1.0]."""
    return max(0.0, min(1.0, value))


def rbbox_to_corners(
    cx: float,
    cy: float,
    width: float,
    height: float,
    angle_rad: float,
) -> list[tuple[float, float]]:
    """Convert center-based rotated bounding box (cx, cy, w, h, angle_rad) to 4 corners."""
    cos_a = math.cos(angle_rad)
    sin_a = math.sin(angle_rad)
    dx = width / 2.0
    dy = height / 2.0
    local_corners = [(-dx, -dy), (dx, -dy), (dx, dy), (-dx, dy)]
    return [
        (cx + lx * cos_a - ly * sin_a, cy + lx * sin_a + ly * cos_a)
        for lx, ly in local_corners
    ]


def corners_to_yolo_obb(
    corners: Sequence[tuple[float, float]],
    image_width: float,
    image_height: float,
    class_id: int = 0,
    clip: bool = True,
) -> str:
    """Convert 4 pixel-space (x, y) corners into a YOLO OBB label line.

    Format: ``<class_id> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>``
    with coordinates normalized by image width and height.
    """
    if len(corners) != 4:
        raise ValueError(f"Expected exactly 4 corners, got {len(corners)}")
    if image_width <= 0 or image_height <= 0:
        raise ValueError(
            f"Image dimensions must be positive, got ({image_width}, {image_height})"
        )

    coords: list[str] = []
    for x, y in corners:
        nx = float(x) / float(image_width)
        ny = float(y) / float(image_height)
        if clip:
            nx = _clamp01(nx)
            ny = _clamp01(ny)
        coords.append(f"{nx:.6f}")
        coords.append(f"{ny:.6f}")

    return f"{class_id} " + " ".join(coords)


def parse_mar20_obb_xml(
    xml_path: Path,
    class_id: int = 0,
    clip: bool = True,
    fallback_image_size: tuple[float, float] | None = None,
) -> list[str]:
    """Parse a MAR20 OBB XML file into YOLO OBB label lines."""
    root = ET.parse(xml_path).getroot()
    size_el = root.find("size")
    width = float(size_el.findtext("width", default="0")) if size_el is not None else 0.0
    height = float(size_el.findtext("height", default="0")) if size_el is not None else 0.0

    if width <= 0 or height <= 0:
        if fallback_image_size is not None:
            width, height = fallback_image_size
        else:
            raise ValueError(f"Invalid image size ({width}, {height}) in {xml_path}")

    lines: list[str] = []
    for obj in root.findall("object"):
        robndbox = obj.find("robndbox")
        if robndbox is None:
            continue

        if robndbox.find("x_left_top") is not None:
            corners = [
                (
                    float(robndbox.findtext(x_tag, default="0")),
                    float(robndbox.findtext(y_tag, default="0")),
                )
                for x_tag, y_tag in CORNER_TAGS
            ]
        elif robndbox.find("cx") is not None:
            cx = float(robndbox.findtext("cx", default="0"))
            cy = float(robndbox.findtext("cy", default="0"))
            w = float(robndbox.findtext("w", default="0"))
            h = float(robndbox.findtext("h", default="0"))
            angle = float(robndbox.findtext("angle", default="0"))
            corners = rbbox_to_corners(cx, cy, w, h, angle)
        else:
            raise ValueError(f"Unsupported <robndbox> format in {xml_path}")

        lines.append(
            corners_to_yolo_obb(
                corners=corners,
                image_width=width,
                image_height=height,
                class_id=class_id,
                clip=clip,
            )
        )

    return lines


def split_dataset(
    image_paths: Iterable[Path],
    control_names: Sequence[str] = CONTROL_IMAGE_NAMES,
    train_ratio: float = 0.8,
    val_ratio: float = 0.1,
    seed: int = 42,
) -> dict[str, list[Path]]:
    """Split images into train/val/test while forcing control images into test."""
    all_images = sorted(image_paths, key=lambda p: p.name)
    control_set = set(control_names)

    control_imgs = [p for p in all_images if p.name in control_set]
    missing = sorted(control_set - {p.name for p in control_imgs})
    if missing:
        raise FileNotFoundError(f"Missing control images in dataset: {missing}")

    remaining = [p for p in all_images if p.name not in control_set]
    rng = random.Random(seed)
    rng.shuffle(remaining)

    n_total = len(all_images)
    n_train = int(n_total * train_ratio)
    n_val = int(n_total * val_ratio)

    train_imgs = remaining[:n_train]
    val_imgs = remaining[n_train : n_train + n_val]
    test_imgs = remaining[n_train + n_val :] + control_imgs

    return {
        "train": sorted(train_imgs, key=lambda p: p.name),
        "val": sorted(val_imgs, key=lambda p: p.name),
        "test": sorted(test_imgs, key=lambda p: p.name),
    }


def build_yolo_obb_dataset(
    mar20_dir: Path,
    output_dir: Path,
    zip_path: Path,
    seed: int = 42,
) -> dict[str, dict[str, int]]:
    """Convert MAR20 OBB dataset to YOLO OBB directory structure and zip archive."""
    images_dir = mar20_dir / "JPEGImages"
    annotations_dir = mar20_dir / "Annotations" / "Oriented Bounding Boxes"

    if not images_dir.is_dir():
        raise FileNotFoundError(f"Images directory not found: {images_dir}")
    if not annotations_dir.is_dir():
        raise FileNotFoundError(f"Annotations directory not found: {annotations_dir}")

    if output_dir.exists():
        shutil.rmtree(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = list(images_dir.glob("*.jpg"))
    splits = split_dataset(image_paths, seed=seed)

    stats: dict[str, dict[str, int]] = {}
    for split_name, split_images in splits.items():
        img_out_dir = output_dir / "images" / split_name
        lbl_out_dir = output_dir / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        obj_count = 0
        for img_path in split_images:
            xml_path = annotations_dir / f"{img_path.stem}.xml"
            if not xml_path.is_file():
                raise FileNotFoundError(f"Annotation XML not found: {xml_path}")

            with Image.open(img_path) as im:
                fallback_size = (float(im.width), float(im.height))

            label_lines = parse_mar20_obb_xml(
                xml_path,
                class_id=0,
                clip=True,
                fallback_image_size=fallback_size,
            )
            obj_count += len(label_lines)

            shutil.copy2(img_path, img_out_dir / img_path.name)
            (lbl_out_dir / f"{img_path.stem}.txt").write_text(
                "\n".join(label_lines) + ("\n" if label_lines else ""),
                encoding="utf-8",
            )

        stats[split_name] = {
            "images": len(split_images),
            "objects": obj_count,
        }

    data_yaml = (
        "path: .\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n\n"
        "names:\n"
        "  0: aircraft\n"
    )
    (output_dir / "data.yaml").write_text(data_yaml, encoding="utf-8")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    if zip_path.exists():
        zip_path.unlink()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(output_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=file_path.relative_to(output_dir))

    return stats


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Prepare MAR20 dataset in Ultralytics YOLO OBB format."
    )
    parser.add_argument(
        "--mar20-dir",
        type=Path,
        default=Path("MAR20"),
        help="Path to the MAR20 root directory.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("tmp_sam2_test/mar20_yolo_obb"),
        help="Output directory for prepared YOLO OBB dataset.",
    )
    parser.add_argument(
        "--zip-path",
        type=Path,
        default=Path("tmp_sam2_test/mar20_yolo_obb.zip"),
        help="Destination zip archive path.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for dataset splitting.",
    )
    args = parser.parse_args()

    stats = build_yolo_obb_dataset(
        mar20_dir=args.mar20_dir,
        output_dir=args.output_dir,
        zip_path=args.zip_path,
        seed=args.seed,
    )

    total_images = sum(s["images"] for s in stats.values())
    total_objects = sum(s["objects"] for s in stats.values())
    print(f"Prepared YOLO OBB dataset at: {args.output_dir}")
    print(f"Created zip archive at: {args.zip_path}")
    for split_name in ("train", "val", "test"):
        s = stats[split_name]
        print(
            f"  {split_name:<5}: {s['images']:>4} images, {s['objects']:>5} objects"
        )
    print(f"  total: {total_images:>4} images, {total_objects:>5} objects")


if __name__ == "__main__":
    main()
