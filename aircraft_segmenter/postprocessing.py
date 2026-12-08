"""Postprocessing utilities for binary aircraft segmentation masks."""

import cv2
import numpy as np


def _to_binary_uint8(mask: np.ndarray) -> np.ndarray:
    """Convert a boolean or numeric mask into a binary uint8 array (0 or 255)."""
    if mask.ndim != 2:
        raise ValueError(f"Expected a 2D mask, got shape {mask.shape}.")
    return np.where(mask > 0, 255, 0).astype(np.uint8)


def keep_largest_component(mask: np.ndarray) -> np.ndarray:
    """
    Keep only the largest connected foreground component in a binary mask.

    Args:
        mask: 2D binary mask (bool, 0/1, or 0/255).

    Returns:
        Binary uint8 mask (0 for background, 255 for foreground).
    """
    binary = _to_binary_uint8(mask)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )

    # Label 0 is the background; if <= 1, there are no foreground components.
    if num_labels <= 1:
        return binary

    areas = stats[1:, cv2.CC_STAT_AREA]
    largest_label = int(np.argmax(areas)) + 1
    return np.where(labels == largest_label, 255, 0).astype(np.uint8)


def remove_small_components(
    mask: np.ndarray, min_area: int = 50
) -> np.ndarray:
    """
    Remove connected foreground components smaller than ``min_area`` pixels.

    Args:
        mask: 2D binary mask (bool, 0/1, or 0/255).
        min_area: Minimum component area in pixels to keep.

    Returns:
        Binary uint8 mask (0 for background, 255 for foreground).
    """
    if min_area < 0:
        raise ValueError("min_area must be non-negative.")

    binary = _to_binary_uint8(mask)
    if min_area == 0:
        return binary

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        binary, connectivity=8
    )
    if num_labels <= 1:
        return binary

    cleaned = np.zeros_like(binary, dtype=np.uint8)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_area:
            cleaned[labels == label_id] = 255

    return cleaned


def clean_mask(
    mask: np.ndarray,
    min_area: int = 50,
    keep_largest: bool = True,
) -> np.ndarray:
    """
    Clean a predicted binary mask by removing noise and keeping the main object.

    Args:
        mask: 2D binary mask (bool, 0/1, or 0/255).
        min_area: Minimum connected component area in pixels.
        keep_largest: If True, retain only the largest connected component.

    Returns:
        Cleaned binary uint8 mask with values 0 and 255.
    """
    cleaned = remove_small_components(mask, min_area=min_area)
    if keep_largest:
        cleaned = keep_largest_component(cleaned)
    return cleaned
