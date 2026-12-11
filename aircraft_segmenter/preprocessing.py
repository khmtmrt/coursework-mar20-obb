"""Image sharpening preprocessing utilities for aircraft crops."""

from typing import Any, Optional

import cv2
import numpy as np

SUPPORTED_SHARPEN_METHODS = (
    "unsharp_mask",
    "kernel",
    "clahe_unsharp",
    "global_contrast",
    "saturation_boost",
)


def _validate_rgb_uint8(image_rgb: np.ndarray) -> np.ndarray:
    """Validate that the input is an (H, W, 3) uint8 RGB image."""
    if not isinstance(image_rgb, np.ndarray):
        raise TypeError("image_rgb must be a numpy.ndarray.")
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3:
        raise ValueError(
            f"Expected RGB image with shape (H, W, 3), got {image_rgb.shape}."
        )
    if image_rgb.dtype != np.uint8:
        return np.clip(image_rgb, 0, 255).astype(np.uint8)
    return image_rgb


def sharpen_unsharp_mask(
    image_rgb: np.ndarray,
    sigma: float = 1.0,
    amount: float = 1.5,
) -> np.ndarray:
    """
    Sharpen an RGB image using Unsharp Masking.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3), uint8.
        sigma: Gaussian blur standard deviation (must be > 0).
        amount: Sharpening strength multiplier.

    Returns:
        Sharpened RGB image array of shape (H, W, 3), uint8.
    """
    if sigma <= 0:
        raise ValueError(f"sigma must be positive, got {sigma}.")

    src = _validate_rgb_uint8(image_rgb)
    blurred = cv2.GaussianBlur(src, (0, 0), sigmaX=sigma, sigmaY=sigma)
    sharpened = cv2.addWeighted(
        src,
        1.0 + amount,
        blurred,
        -amount,
        0.0,
        dtype=cv2.CV_32F,
    )
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def sharpen_kernel(
    image_rgb: np.ndarray,
    strength: float = 1.0,
) -> np.ndarray:
    """
    Sharpen an RGB image using a 2D convolution sharpening kernel.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3), uint8.
        strength: Sharpening weight for the 4-neighbor Laplacian kernel.

    Returns:
        Sharpened RGB image array of shape (H, W, 3), uint8.
    """
    src = _validate_rgb_uint8(image_rgb)
    kernel = np.array(
        [
            [0.0, -strength, 0.0],
            [-strength, 1.0 + 4.0 * strength, -strength],
            [0.0, -strength, 0.0],
        ],
        dtype=np.float32,
    )
    sharpened = cv2.filter2D(src, cv2.CV_32F, kernel)
    return np.clip(sharpened, 0, 255).astype(np.uint8)


def sharpen_clahe_unsharp(
    image_rgb: np.ndarray,
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
    sigma: float = 1.0,
    amount: float = 1.2,
) -> np.ndarray:
    """
    Enhance local contrast on the LAB L-channel with CLAHE, then apply Unsharp Masking.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3), uint8.
        clip_limit: Threshold for contrast limiting in CLAHE.
        tile_grid_size: Grid size (rows, cols) for histogram equalization.
        sigma: Gaussian blur standard deviation for unsharp masking.
        amount: Unsharp masking strength multiplier.

    Returns:
        Enhanced and sharpened RGB image array of shape (H, W, 3), uint8.
    """
    src = _validate_rgb_uint8(image_rgb)
    lab = cv2.cvtColor(src, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    l_enhanced = clahe.apply(l_ch)

    lab_enhanced = cv2.merge((l_enhanced, a_ch, b_ch))
    rgb_enhanced = cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2RGB)
    return sharpen_unsharp_mask(rgb_enhanced, sigma=sigma, amount=amount)


def enhance_global_contrast(
    image_rgb: np.ndarray,
    alpha: float = 1.25,
    beta: float = -15.0,
) -> np.ndarray:
    """
    Adjust global contrast and brightness of an RGB image via linear scaling.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3), uint8.
        alpha: Contrast gain multiplier.
        beta: Brightness offset added after scaling.

    Returns:
        Contrast-adjusted RGB image array of shape (H, W, 3), uint8.
    """
    src = _validate_rgb_uint8(image_rgb)
    return cv2.convertScaleAbs(src, alpha=alpha, beta=beta)


def enhance_saturation(
    image_rgb: np.ndarray,
    scale: float = 1.4,
) -> np.ndarray:
    """
    Scale the HSV saturation channel of an RGB image.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3), uint8.
        scale: Multiplicative factor for the HSV S-channel (must be >= 0).

    Returns:
        Saturation-adjusted RGB image array of shape (H, W, 3), uint8.
    """
    if scale < 0:
        raise ValueError(f"scale must be non-negative, got {scale}.")

    src = _validate_rgb_uint8(image_rgb)
    hsv = cv2.cvtColor(src, cv2.COLOR_RGB2HSV).astype(np.float32)
    hsv[:, :, 1] = np.clip(hsv[:, :, 1] * scale, 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)


def apply_sharpening(
    image_rgb: np.ndarray,
    method: Optional[str] = None,
    **kwargs: Any,
) -> np.ndarray:
    """
    Apply a configured preprocessing/sharpening method to an RGB image.

    Args:
        image_rgb: Input RGB image array of shape (H, W, 3), uint8.
        method: Preprocessing method name: ``None``, ``"unsharp_mask"``,
            ``"kernel"``, ``"clahe_unsharp"``, ``"global_contrast"``,
            or ``"saturation_boost"``.
        **kwargs: Additional keyword arguments forwarded to the chosen function.

    Returns:
        Processed RGB image array of shape (H, W, 3), uint8.

    Raises:
        ValueError: If ``method`` is not ``None`` or a supported method name.
    """
    src = _validate_rgb_uint8(image_rgb)

    if method is None:
        return src.copy()

    dispatch = {
        "unsharp_mask": sharpen_unsharp_mask,
        "kernel": sharpen_kernel,
        "clahe_unsharp": sharpen_clahe_unsharp,
        "global_contrast": enhance_global_contrast,
        "saturation_boost": enhance_saturation,
    }
    if method not in dispatch:
        raise ValueError(
            f"Unknown sharpening method '{method}'. "
            f"Expected None or one of {SUPPORTED_SHARPEN_METHODS}."
        )

    return dispatch[method](src, **kwargs)
