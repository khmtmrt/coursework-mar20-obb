"""Aircraft segmentation package using SAM2."""

from aircraft_segmenter.postprocessing import (
    clean_mask,
    detect_shadow_in_mask_lab,
    keep_largest_component,
    remove_shadow_lab,
    remove_small_components,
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
    "clean_mask",
    "detect_shadow_in_mask_lab",
    "keep_largest_component",
    "remove_shadow_lab",
    "remove_small_components",
    "overlay_mask",
    "plot_comparison_grid",
    "plot_segmentation_grid",
    "save_segmentation_dataset",
]
