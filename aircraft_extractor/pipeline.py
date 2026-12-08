from typing import Literal
from pathlib import Path

import numpy as np
from PIL import Image

from aircraft_extractor.detector import AircraftDetector
from aircraft_extractor.bbox_utils import filter_detections
from aircraft_extractor.crop_extractor import AircraftCropExtractor


class AircraftExtractionPipeline:
    """
    Complete aircraft extraction pipeline.

    Workflow:
        1. Detect aircraft using Grounding DINO.
        2. Filter detections.
        3. Extract individual aircraft crops.
        4. Return crops and metadata in memory.

    No files are written to disk.
    """

    def __init__(
        self,
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        padding_ratio: float = 0.10,
        min_box_width: int = 10,
        min_box_height: int = 10,
        nms_threshold: float = 0.70,
        detector: AircraftDetector | None = None,
        model_size: Literal["tiny", "base"] = "base"
    ):
        """
        Args:
            box_threshold (float): Grounding DINO box confidence threshold.
            text_threshold (float): Grounding DINO text confidence threshold.
            padding_ratio (float): Padding around each detected bounding box.
            min_box_width (int): Minimum allowed detection width in pixels.
            min_box_height (int): Minimum allowed detection height in pixels.
            nms_threshold (float): IoU threshold for Non-Maximum Suppression.
                Set to 1.0 to effectively disable NMS.
            detector: Optional pre-initialized AircraftDetector instance.
                Useful when reusing an existing detector.
        """

        self.box_threshold = box_threshold
        self.text_threshold = text_threshold

        self.min_box_width = min_box_width
        self.min_box_height = min_box_height
        self.nms_threshold = nms_threshold

        # Initialize Grounding DINO only once
        self.detector = detector or AircraftDetector(
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            model_size=model_size
        )

        # Initialize crop extractor
        self.crop_extractor = AircraftCropExtractor(
            padding_ratio=padding_ratio
        )

    @staticmethod
    def _load_image(image):
        """
        Convert an image path, PIL image, or NumPy array into an RGB PIL image.
        """

        if isinstance(image, (str, Path)):
            return Image.open(image).convert("RGB")

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, np.ndarray):
            return Image.fromarray(image).convert("RGB")

        raise TypeError(
            "Image must be a file path, PIL Image, or NumPy array."
        )

    def process_image(self, image, image_name=None):
        """
        Process one image and extract all detected aircraft.

        Args:
            image: Image path, PIL Image, or RGB NumPy array.
            image_name (str, optional): Original image filename.
                If omitted, it is inferred from the path or PIL image.

        Returns:
            list: List of aircraft crop dictionaries.

        Each dictionary contains:
            - crop_id
            - original_image
            - image
            - bbox
            - original_bbox
            - crop_coordinates
            - confidence
            - label
        """

        # Load image
        pil_image = self._load_image(image)

        # Determine original image filename
        # Determine original image filename
        if image_name is None:
            if isinstance(image, (str, Path)):
                image_name = Path(image).name
            else:
                image_name = "image"

        # Step 1: Detect aircraft
        detections = self.detector.detect(pil_image)

        # Step 2: Filter detections
        image_width, image_height = pil_image.size

        filtered_detections = filter_detections(
            detections,
            image_width=image_width,
            image_height=image_height,
            min_box_width=self.min_box_width,
            min_box_height=self.min_box_height,
            nms_threshold=self.nms_threshold
        )

        # Step 3: Extract aircraft crops
        aircraft_crops = self.crop_extractor.extract_crops(
            image=pil_image,
            detections=filtered_detections,
            image_name=image_name
        )

        return aircraft_crops

    def process_dataset(self, image_dir):
        """
        Process all images in a directory incrementally.

        Args:
            image_dir (str or Path): Directory containing images.

        Yields:
            dict: Results for one image at a time:
                {
                    "image_name": str,
                    "crops": list
                }

        This generator avoids storing crops from the entire dataset
        in memory simultaneously.
        """

        image_dir = Path(image_dir)

        if not image_dir.is_dir():
            raise NotADirectoryError(
                f"Image directory does not exist: {image_dir}"
            )

        supported_extensions = {
            ".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"
        }

        image_paths = sorted(
            path for path in image_dir.iterdir()
            if path.is_file() and path.suffix.lower() in supported_extensions
        )

        for image_path in image_paths:

            crops = self.process_image(image_path)

            yield {
                "image_name": image_path.name,
                "crops": crops
            }
