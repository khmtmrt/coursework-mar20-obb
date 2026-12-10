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


def detect_shadow_in_mask_lab(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    min_pixels: int = 100,
    min_dark_frac: float = 0.10,
    max_dark_frac: float = 0.65,
    max_dark_mean: float = 75.0,
    min_bright_mean: float = 115.0,
    min_bimodal_gap: float = 55.0,
    min_p90_p10: float = 45.0,
    min_std: float = 18.0,
) -> dict[str, object]:
    """
    Analyze LAB lightness inside a mask to detect high-contrast cast shadows.

    Checks both bimodality and absolute lightness bounds so uniformly dark
    aircraft are not misclassified as having a shadow.
    """
    binary = _to_binary_uint8(mask)
    lab = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2LAB)
    l_channel = lab[:, :, 0]
    l_vals = l_channel[binary > 0]

    if l_vals.size < min_pixels:
        return {
            "shadow_detected": False,
            "l_channel": l_channel,
            "otsu_thresh": 0.0,
            "dark_frac": 0.0,
            "mean_l_dark": 0.0,
            "mean_l_bright": 0.0,
            "bimodal_gap": 0.0,
            "p90_p10": 0.0,
            "l_std": 0.0,
        }

    otsu_thresh, _ = cv2.threshold(
        l_vals.reshape(-1, 1).astype(np.uint8),
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU,
    )
    dark_vals = l_vals[l_vals <= otsu_thresh]
    bright_vals = l_vals[l_vals > otsu_thresh]

    dark_frac = float(dark_vals.size) / float(l_vals.size)
    mean_l_dark = float(np.mean(dark_vals)) if dark_vals.size > 0 else 0.0
    mean_l_bright = float(np.mean(bright_vals)) if bright_vals.size > 0 else 0.0
    bimodal_gap = (
        mean_l_bright - mean_l_dark
        if dark_vals.size > 0 and bright_vals.size > 0
        else 0.0
    )

    p10, p90 = np.percentile(l_vals, [10, 90])
    p90_p10 = float(p90 - p10)
    l_std = float(np.std(l_vals))

    shadow_detected = (
        min_dark_frac <= dark_frac <= max_dark_frac
        and mean_l_dark < max_dark_mean
        and mean_l_bright > min_bright_mean
        and bimodal_gap > min_bimodal_gap
        and p90_p10 >= min_p90_p10
        and l_std >= min_std
    )

    return {
        "shadow_detected": bool(shadow_detected),
        "l_channel": l_channel,
        "otsu_thresh": float(otsu_thresh),
        "dark_frac": dark_frac,
        "mean_l_dark": mean_l_dark,
        "mean_l_bright": mean_l_bright,
        "bimodal_gap": bimodal_gap,
        "p90_p10": p90_p10,
        "l_std": l_std,
    }


def remove_shadow_lab(
    image_rgb: np.ndarray,
    mask: np.ndarray,
    min_area: int = 50,
    keep_largest: bool = True,
    max_thresh: float = 85.0,
    max_removed_frac: float = 0.55,
) -> np.ndarray:
    """
    Remove a dark cast shadow from a binary mask using LAB lightness gating.

    Falls back to the original mask if no high-contrast shadow is detected or if
    more than ``max_removed_frac`` of the mask area would be removed.
    """
    binary = _to_binary_uint8(mask)
    shadow_info = detect_shadow_in_mask_lab(image_rgb, binary)
    if not shadow_info["shadow_detected"]:
        return binary

    l_channel = shadow_info["l_channel"]
    thresh = min(float(shadow_info["otsu_thresh"]), max_thresh)
    refined = np.where((binary > 0) & (l_channel > thresh), 255, 0).astype(
        np.uint8
    )

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    refined = cv2.morphologyEx(refined, cv2.MORPH_OPEN, kernel)
    refined = cv2.morphologyEx(refined, cv2.MORPH_CLOSE, kernel)
    refined = clean_mask(refined, min_area=min_area, keep_largest=keep_largest)

    base_area = int(np.count_nonzero(binary))
    refined_area = int(np.count_nonzero(refined))
    if refined_area == 0 or (
        base_area > 0 and (base_area - refined_area) / base_area > max_removed_frac
    ):
        return binary
    return refined
