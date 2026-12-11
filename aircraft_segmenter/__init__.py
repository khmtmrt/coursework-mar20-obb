"""Aircraft segmentation package using SAM2."""

from aircraft_segmenter.postprocessing import (
    clean_mask,
    detect_shadow_in_mask_lab,
    keep_largest_component,
    remove_shadow_lab,
    remove_small_components,
)
from aircraft_segmenter.preprocessing import (
    apply_sharpening,
    enhance_global_contrast,
    enhance_saturation,
    sharpen_clahe_unsharp,
    sharpen_kernel,
    sharpen_unsharp_mask,
)
from aircraft_segmenter.segmenter import (
    AircraftSegmenter,
    save_segmentation_dataset,
)
from aircraft_segmenter.visualization import (
    overlay_mask,
    plot_comparison_grid,
    plot_segmentation_grid,
)

__all__ = [
    "AircraftSegmenter",
    "apply_sharpening",
    "clean_mask",
    "detect_shadow_in_mask_lab",
    "enhance_global_contrast",
    "enhance_saturation",
    "keep_largest_component",
    "remove_shadow_lab",
    "remove_small_components",
    "sharpen_clahe_unsharp",
    "sharpen_kernel",
    "sharpen_unsharp_mask",
    "overlay_mask",
    "plot_comparison_grid",
    "plot_segmentation_grid",
    "save_segmentation_dataset",
]
