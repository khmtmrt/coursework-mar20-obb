"""Unit tests for MAR20 OBB to Ultralytics YOLO OBB conversion."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.prepare_mar20_obb import (  # noqa: E402
    CONTROL_IMAGE_NAMES,
    corners_to_yolo_obb,
    parse_mar20_obb_xml,
    rbbox_to_corners,
    split_dataset,
)


def test_corners_to_yolo_obb_normalization() -> None:
    corners = [(100.0, 200.0), (300.0, 200.0), (300.0, 400.0), (100.0, 400.0)]
    line = corners_to_yolo_obb(corners, image_width=1000.0, image_height=800.0)
    parts = line.split()

    assert parts[0] == "0"
    vals = [float(v) for v in parts[1:]]
    assert vals == pytest.approx(
        [0.1, 0.25, 0.3, 0.25, 0.3, 0.5, 0.1, 0.5],
        abs=1e-6,
    )


def test_corners_to_yolo_obb_rotated_rectangle() -> None:
    cx, cy, w, h = 400.0, 300.0, 200.0, 100.0
    angle = math.pi / 4.0  # 45 degrees
    corners = rbbox_to_corners(cx, cy, w, h, angle)
    line = corners_to_yolo_obb(corners, image_width=800.0, image_height=600.0)
    parts = line.split()

    assert parts[0] == "0"
    vals = [float(v) for v in parts[1:]]
    xs = vals[0::2]
    ys = vals[1::2]

    # Center of normalized corners must equal (cx / 800, cy / 600) = (0.5, 0.5).
    assert sum(xs) / 4.0 == pytest.approx(0.5, abs=1e-5)
    assert sum(ys) / 4.0 == pytest.approx(0.5, abs=1e-5)

    # Verify rotated dimensions in pixel space are preserved.
    px_corners = [(x * 800.0, y * 600.0) for x, y in zip(xs, ys)]
    edge1 = math.hypot(
        px_corners[1][0] - px_corners[0][0],
        px_corners[1][1] - px_corners[0][1],
    )
    edge2 = math.hypot(
        px_corners[2][0] - px_corners[1][0],
        px_corners[2][1] - px_corners[1][1],
    )
    assert edge1 == pytest.approx(w, abs=1e-2)
    assert edge2 == pytest.approx(h, abs=1e-2)


def test_corners_to_yolo_obb_clips_out_of_bounds() -> None:
    corners = [(-15.0, 10.0), (520.0, -5.0), (510.0, 410.0), (-2.0, 390.0)]
    line = corners_to_yolo_obb(corners, image_width=500.0, image_height=400.0, clip=True)
    vals = [float(v) for v in line.split()[1:]]

    assert all(0.0 <= v <= 1.0 for v in vals)
    assert vals[0] == pytest.approx(0.0, abs=1e-6)
    assert vals[2] == pytest.approx(1.0, abs=1e-6)
    assert vals[3] == pytest.approx(0.0, abs=1e-6)
    assert vals[5] == pytest.approx(1.0, abs=1e-6)


def test_corners_to_yolo_obb_validation_errors() -> None:
    with pytest.raises(ValueError):
        corners_to_yolo_obb([(0.0, 0.0)], image_width=100.0, image_height=100.0)
    with pytest.raises(ValueError):
        corners_to_yolo_obb(
            [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)],
            image_width=0.0,
            image_height=100.0,
        )


def test_parse_mar20_obb_xml_corner_format(tmp_path: Path) -> None:
    xml_content = """<annotation>
    <filename>sample.jpg</filename>
    <size><width>800</width><height>400</height><depth>3</depth></size>
    <object>
        <type>robndbox</type>
        <name>A10</name>
        <robndbox>
            <x_left_top>80</x_left_top>
            <y_left_top>40</y_left_top>
            <x_right_top>240</x_right_top>
            <y_right_top>80</y_right_top>
            <x_right_bottom>200</x_right_bottom>
            <y_right_bottom>160</y_right_bottom>
            <x_left_bottom>40</x_left_bottom>
            <y_left_bottom>120</y_left_bottom>
        </robndbox>
    </object>
</annotation>"""
    xml_file = tmp_path / "sample.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    lines = parse_mar20_obb_xml(xml_file, class_id=0)
    assert len(lines) == 1
    parts = lines[0].split()
    assert parts[0] == "0"
    vals = [float(v) for v in parts[1:]]
    assert vals == pytest.approx(
        [0.1, 0.1, 0.3, 0.2, 0.25, 0.4, 0.05, 0.3],
        abs=1e-6,
    )


def test_parse_mar20_obb_xml_cxcywh_angle_format(tmp_path: Path) -> None:
    xml_content = f"""<annotation>
    <filename>rot.jpg</filename>
    <size><width>1000</width><height>1000</height><depth>3</depth></size>
    <object>
        <type>robndbox</type>
        <name>A2</name>
        <robndbox>
            <cx>500</cx>
            <cy>500</cy>
            <w>200</w>
            <h>100</h>
            <angle>{math.pi / 2.0}</angle>
        </robndbox>
    </object>
</annotation>"""
    xml_file = tmp_path / "rot.xml"
    xml_file.write_text(xml_content, encoding="utf-8")

    lines = parse_mar20_obb_xml(xml_file, class_id=0)
    assert len(lines) == 1
    vals = [float(v) for v in lines[0].split()[1:]]
    # At 90 degrees, width=200 along Y (dy=0.1) and height=100 along X (dx=0.05).
    xs = vals[0::2]
    ys = vals[1::2]
    assert min(xs) == pytest.approx(0.45, abs=1e-5)
    assert max(xs) == pytest.approx(0.55, abs=1e-5)
    assert min(ys) == pytest.approx(0.40, abs=1e-5)
    assert max(ys) == pytest.approx(0.60, abs=1e-5)


def test_split_dataset_places_control_images_in_test() -> None:
    all_names = list(CONTROL_IMAGE_NAMES) + [f"img_{i}.jpg" for i in range(95)]
    fake_paths = [Path(name) for name in all_names]

    splits = split_dataset(fake_paths, seed=42)
    assert len(splits["train"]) == 80
    assert len(splits["val"]) == 10
    assert len(splits["test"]) == 10

    test_names = {p.name for p in splits["test"]}
    for ctrl in CONTROL_IMAGE_NAMES:
        assert ctrl in test_names

    train_names = {p.name for p in splits["train"]}
    val_names = {p.name for p in splits["val"]}
    assert train_names.isdisjoint(val_names)
    assert train_names.isdisjoint(test_names)
    assert val_names.isdisjoint(test_names)
