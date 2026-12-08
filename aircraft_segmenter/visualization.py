"""Visualization helpers for aircraft segmentation masks."""

import sys
from pathlib import Path
from typing import Optional, Sequence, Union

import matplotlib

if (
    "ipykernel" not in sys.modules
    and "inline" not in matplotlib.get_backend().lower()
):
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


def _to_rgb_uint8(
    image: Union[str, Path, Image.Image, np.ndarray],
) -> np.ndarray:
    """Load or convert an image into an RGB uint8 NumPy array."""
    if isinstance(image, (str, Path)):
        with Image.open(image) as img:
            return np.asarray(img.convert("RGB"), dtype=np.uint8)
    if isinstance(image, Image.Image):
        return np.asarray(image.convert("RGB"), dtype=np.uint8)
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return np.asarray(
                Image.fromarray(image).convert("RGB"), dtype=np.uint8
            )
        return image[:, :, :3].astype(np.uint8, copy=False)
    raise TypeError("Image must be a file path, PIL Image, or NumPy array.")


def overlay_mask(
    image: Union[str, Path, Image.Image, np.ndarray],
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
) -> np.ndarray:
    """
    Overlay a semi-transparent binary mask onto an RGB crop image.

    Args:
        image: Input crop image (path, PIL Image, or NumPy array).
        mask: 2D binary mask (bool, 0/1, or 0/255).
        color: RGB color tuple for the mask overlay.
        alpha: Mask opacity in [0.0, 1.0].

    Returns:
        RGB uint8 NumPy array with the mask blended onto the image.
    """
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be between 0.0 and 1.0.")

    rgb = _to_rgb_uint8(image).astype(np.float32)
    if mask.shape[:2] != rgb.shape[:2]:
        raise ValueError(
            f"Mask shape {mask.shape[:2]} does not match image shape {rgb.shape[:2]}."
        )

    foreground = mask > 0
    overlay = rgb.copy()
    color_arr = np.array(color, dtype=np.float32)
    overlay[foreground] = (1.0 - alpha) * rgb[foreground] + alpha * color_arr

    return np.clip(overlay, 0, 255).astype(np.uint8)


def plot_segmentation_grid(
    samples: Sequence[
        tuple[Union[str, Path, Image.Image, np.ndarray], np.ndarray]
    ],
    titles: Optional[Sequence[str]] = None,
    cols: int = 4,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
    figsize: tuple[int, int] = (16, 12),
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Build a grid of mask-overlayed crop examples for visual inspection.

    Args:
        samples: Sequence of ``(image, mask)`` pairs.
        titles: Optional subplot titles matching ``samples``.
        cols: Number of columns in the grid.
        color: RGB color tuple for mask overlays.
        alpha: Mask opacity in [0.0, 1.0].
        figsize: Matplotlib figure size.
        save_path: Optional path to save the rendered grid image.
        show: Whether to call ``plt.show()``.

    Returns:
        The created Matplotlib ``Figure``.
    """
    if not samples:
        raise ValueError("samples must not be empty.")
    if cols < 1:
        raise ValueError("cols must be at least 1.")

    rows = (len(samples) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=figsize)
    axes_flat = np.atleast_1d(axes).ravel()

    for idx, ax in enumerate(axes_flat):
        if idx < len(samples):
            img, mask = samples[idx]
            blended = overlay_mask(img, mask, color=color, alpha=alpha)
            ax.imshow(blended)
            if titles is not None and idx < len(titles):
                ax.set_title(titles[idx])
        ax.axis("off")

    plt.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig


def plot_comparison_grid(
    samples: Sequence[
        tuple[Union[str, Path, Image.Image, np.ndarray], np.ndarray]
    ],
    titles: Optional[Sequence[str]] = None,
    color: tuple[int, int, int] = (0, 255, 0),
    alpha: float = 0.45,
    figsize: Optional[tuple[int, int]] = None,
    save_path: Optional[Union[str, Path]] = None,
    show: bool = True,
) -> plt.Figure:
    """
    Plot a 3-column grid: original crop, mask overlay, and binary mask.

    Args:
        samples: Sequence of ``(image, mask)`` pairs.
        titles: Optional row titles matching ``samples``.
        color: RGB color tuple for mask overlays.
        alpha: Mask opacity in [0.0, 1.0].
        figsize: Optional Matplotlib figure size.
        save_path: Optional path to save the rendered grid image.
        show: Whether to call ``plt.show()``.

    Returns:
        The created Matplotlib ``Figure``.
    """
    if not samples:
        raise ValueError("samples must not be empty.")

    rows = len(samples)
    resolved_figsize = figsize or (12, 4 * rows)
    fig, axes = plt.subplots(rows, 3, figsize=resolved_figsize)
    if rows == 1:
        axes = np.expand_dims(axes, axis=0)

    for idx, (img, mask) in enumerate(samples):
        rgb = _to_rgb_uint8(img)
        blended = overlay_mask(rgb, mask, color=color, alpha=alpha)
        label = titles[idx] if titles is not None and idx < len(titles) else f"Sample {idx + 1}"

        axes[idx, 0].imshow(rgb)
        axes[idx, 0].set_title(f"{label} (Crop)")
        axes[idx, 0].axis("off")

        axes[idx, 1].imshow(blended)
        axes[idx, 1].set_title(f"{label} (Overlay)")
        axes[idx, 1].axis("off")

        axes[idx, 2].imshow(mask, cmap="gray", vmin=0, vmax=255)
        axes[idx, 2].set_title(f"{label} (Mask)")
        axes[idx, 2].axis("off")

    plt.tight_layout()

    if save_path is not None:
        out_path = Path(save_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_path, dpi=150, bbox_inches="tight")

    return fig
