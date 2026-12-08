
import numpy as np
from PIL import Image


class AircraftCropExtractor:
    """
    Extract individual aircraft crops from an image using detected bounding boxes.

    Crops are returned as RGB NumPy arrays, together with metadata required
    by downstream modules such as SAM2.
    """

    def __init__(self, padding_ratio=0.10):
        """
        Args:
            padding_ratio (float): Fraction of the bounding-box width and
                height to add as padding on each side.
                For example, 0.10 adds 10% of the box width/height
                to each corresponding side.
        """
        if padding_ratio < 0:
            raise ValueError("padding_ratio must be non-negative.")

        self.padding_ratio = padding_ratio

    def extract_crop(self, image, detection, crop_id):
        """
        Extract one aircraft crop.

        Args:
            image: PIL Image or RGB NumPy array (H, W, 3).
            detection (dict): Detection containing bbox, confidence and label.
            crop_id (str): Unique identifier for this aircraft crop.

        Returns:
            dict: Crop image and associated metadata.
        """

        # Convert image to RGB NumPy array
        if isinstance(image, Image.Image):
            image = np.array(image.convert("RGB"))
        else:
            image = np.asarray(image)

        if image.ndim != 3 or image.shape[2] != 3:
            raise ValueError("Image must have shape (H, W, 3).")

        image_height, image_width = image.shape[:2]

        # Read detection bounding box
        x_min, y_min, x_max, y_max = detection["bbox"]

        # Validate bounding box
        if not (
            0 <= x_min < x_max <= image_width
            and 0 <= y_min < y_max <= image_height
        ):
            raise ValueError(f"Invalid bounding box: {detection['bbox']}")

        # Calculate padding in pixels
        box_width = x_max - x_min
        box_height = y_max - y_min

        pad_x = round(box_width * self.padding_ratio)
        pad_y = round(box_height * self.padding_ratio)

        # Expand bounding box and clip to image boundaries
        crop_x_min = max(0, x_min - pad_x)
        crop_y_min = max(0, y_min - pad_y)
        crop_x_max = min(image_width, x_max + pad_x)
        crop_y_max = min(image_height, y_max + pad_y)

        # Extract crop
        crop = image[
            crop_y_min:crop_y_max,
            crop_x_min:crop_x_max
        ].copy()

        # Convert original bounding box to crop-relative coordinates
        crop_bbox = [
            x_min - crop_x_min,
            y_min - crop_y_min,
            x_max - crop_x_min,
            y_max - crop_y_min
        ]

        return {
            "crop_id": crop_id,
            "image": crop,
            "bbox": crop_bbox,
            "original_bbox": [x_min, y_min, x_max, y_max],
            "crop_coordinates": [
                crop_x_min,
                crop_y_min,
                crop_x_max,
                crop_y_max
            ],
            "confidence": detection["confidence"],
            "label": detection["label"]
        }

    def extract_crops(self, image, detections, image_name):
        """
        Extract crops for all detections in an image.

        Args:
            image: PIL Image or RGB NumPy array.
            detections (list): List of detection dictionaries.
            image_name (str): Original image filename.

        Returns:
            list: One crop dictionary per detection.
        """

        image_stem = image_name.rsplit(".", 1)[0]

        crops = []

        for index, detection in enumerate(detections, start=1):
            crop_id = f"{image_stem}_aircraft_{index:03d}"

            crop_data = self.extract_crop(
                image=image,
                detection=detection,
                crop_id=crop_id
            )

            crop_data["original_image"] = image_name

            crops.append(crop_data)

        return crops
