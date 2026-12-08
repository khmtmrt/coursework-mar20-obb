
import numpy as np


def validate_bbox(
    bbox: list,
    image_width: int,
    image_height: int,
) -> bool:
    """
    Validate a bounding box against image dimensions.

    Bounding box format: [x_min, y_min, x_max, y_max].

    Returns:
        True if the bounding box is valid, False otherwise.
    """

    if len(bbox) != 4:
        return False

    x_min, y_min, x_max, y_max = bbox

    # Check that coordinates are finite numbers.
    if not np.all(np.isfinite(bbox)):
        return False

    # Check image boundaries.
    if not (
        0 <= x_min < x_max <= image_width
        and 0 <= y_min < y_max <= image_height
    ):
        return False

    return True


def calculate_iou(
    bbox1: list,
    bbox2: list,
) -> float:
    """
    Calculate Intersection over Union (IoU) between two boxes.

    Bounding box format: [x_min, y_min, x_max, y_max].
    """

    x1_min, y1_min, x1_max, y1_max = bbox1
    x2_min, y2_min, x2_max, y2_max = bbox2

    # Calculate intersection coordinates.
    intersection_x_min = max(x1_min, x2_min)
    intersection_y_min = max(y1_min, y2_min)

    intersection_x_max = min(x1_max, x2_max)
    intersection_y_max = min(y1_max, y2_max)

    # Calculate intersection area.
    intersection_width = max(
        0, intersection_x_max - intersection_x_min
    )

    intersection_height = max(
        0, intersection_y_max - intersection_y_min
    )

    intersection_area = intersection_width * intersection_height

    # Calculate individual bounding box areas.
    area1 = (
        (x1_max - x1_min) *
        (y1_max - y1_min)
    )

    area2 = (
        (x2_max - x2_min) *
        (y2_max - y2_min)
    )

    union_area = area1 + area2 - intersection_area

    if union_area <= 0:
        return 0.0

    return intersection_area / union_area


def apply_nms(
    detections: list[dict],
    iou_threshold: float = 0.70,
    class_agnostic: bool = True,
) -> list[dict]:
    """
    Apply Non-Maximum Suppression to remove duplicate detections.

    Detections are sorted by confidence, highest first. Overlapping
    detections are suppressed when their IoU exceeds the threshold.

    Args:
        detections: List of detection dictionaries.
        iou_threshold: Maximum allowed IoU between retained boxes.
        class_agnostic: If True, suppress overlapping boxes regardless
            of their labels. If False, compare only boxes with matching labels.

    Returns:
        List of detections after NMS.
    """

    if not 0.0 <= iou_threshold <= 1.0:
        raise ValueError("iou_threshold must be between 0 and 1.")

    if not detections:
        return []

    # Sort detections by confidence, highest first.
    sorted_detections = sorted(
        detections,
        key=lambda detection: detection["confidence"],
        reverse=True,
    )

    kept_detections = []

    while sorted_detections:

        # Select the highest-confidence detection.
        current = sorted_detections.pop(0)

        kept_detections.append(current)

        remaining_detections = []

        for detection in sorted_detections:

            # Compare detections 
            if (
                not class_agnostic
                and detection["label"] != current["label"]
            ):
                remaining_detections.append(detection)
                continue

            iou = calculate_iou(
                current["bbox"],
                detection["bbox"],
            )

            # Keep detections with sufficiently low overlap.
            if iou <= iou_threshold:
                remaining_detections.append(detection)

        sorted_detections = remaining_detections

    return kept_detections


def filter_detections(
    detections: list[dict],
    image_width: int,
    image_height: int,
    min_box_width: int = 10,
    min_box_height: int = 10,
    nms_threshold: float = 0.70,
    class_agnostic: bool = True
) -> list[dict]:
    """
    Validate and filter Grounding DINO detections.

    Filtering steps:
        1. Validate bounding boxes.
        2. Remove boxes below minimum dimensions.
        3. Apply class-aware Non-Maximum Suppression.

    Args:
        detections: Raw detections from AircraftDetector.
        image_width: Original image width.
        image_height: Original image height.
        min_box_width: Minimum accepted bounding box width.
        min_box_height: Minimum accepted bounding box height.
        nms_threshold: IoU threshold for NMS.

    Returns:
        Filtered list of detections.
    """

    if min_box_width < 0 or min_box_height < 0:
        raise ValueError("Minimum box dimensions cannot be negative.")

    valid_detections = []

    for detection in detections:

        bbox = detection["bbox"]

        # Reject invalid bounding boxes.
        if not validate_bbox(
            bbox,
            image_width,
            image_height,
        ):
            continue

        x_min, y_min, x_max, y_max = bbox

        box_width = x_max - x_min
        box_height = y_max - y_min

        # Reject excessively small bounding boxes.
        if (
            box_width < min_box_width
            or box_height < min_box_height
        ):
            continue

        valid_detections.append(detection)

    # Remove overlapping duplicate detections.
    filtered_detections = apply_nms(
        valid_detections,
        iou_threshold=nms_threshold,
        class_agnostic=class_agnostic
    )

    return filtered_detections


def xywh_to_xyxy(
    bbox: list,
) -> list:
    """
    Convert bounding box from [x, y, width, height]
    to [x_min, y_min, x_max, y_max].
    """

    x, y, width, height = bbox

    return [
        x,
        y,
        x + width,
        y + height,
    ]
