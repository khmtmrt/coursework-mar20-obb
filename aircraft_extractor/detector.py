from pathlib import Path
from typing import Union, Literal

import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoProcessor,
    AutoModelForZeroShotObjectDetection,
)


class AircraftDetector:
    """
    Zero-shot aircraft detector based on Grounding DINO.

    Detects aircraft in satellite images using text prompts and returns
    bounding boxes in absolute pixel coordinates (xyxy format).
    """

    def __init__(
        self,
        model_size: Literal["tiny", "base"] = "base",
        box_threshold: float = 0.30,
        text_threshold: float = 0.25,
        device: str = "auto",
        prompts: tuple = ("airplane", "aircraft"),
    ):
        """
        Initialize the Grounding DINO model.

        Args:
            model_name: Hugging Face model identifier.
            box_threshold: Minimum confidence for object detection.
            text_threshold: Minimum confidence for text matching.
            device: "auto", "cuda", "mps", or "cpu".
            prompts: Text prompts describing the objects to detect.
        """

        if not 0.0 <= box_threshold <= 1.0:
            raise ValueError("box_threshold must be between 0 and 1.")

        if not 0.0 <= text_threshold <= 1.0:
            raise ValueError("text_threshold must be between 0 and 1.")

        if not prompts:
            raise ValueError("At least one detection prompt is required.")

        self.model_name = f"IDEA-Research/grounding-dino-{model_size}"
        self.box_threshold = box_threshold
        self.text_threshold = text_threshold
        self.prompts = prompts

        self.device = self._select_device(device)

        # Grounding DINO uses periods to separate text categories.
        self.text_prompt = " . ".join(prompts) + " ."

        print(f"Loading Grounding DINO: {self.model_name}")
        print(f"Using device: {self.device}")

        # Load image processor and model.
        self.processor = AutoProcessor.from_pretrained(self.model_name)

        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(
            self.model_name
        ).to(self.device)

        self.model.eval()

        print("Grounding DINO loaded successfully.")

    @staticmethod
    def _select_device(device: str) -> torch.device:
        """Select the inference device."""

        if device == "auto":
            if torch.cuda.is_available():
                return torch.device("cuda")

            if (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            ):
                return torch.device("mps")

            return torch.device("cpu")

        selected_device = torch.device(device)

        if selected_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available.")

        if (
            selected_device.type == "mps"
            and (
                not hasattr(torch.backends, "mps")
                or not torch.backends.mps.is_available()
            )
        ):
            raise RuntimeError("MPS was requested but is not available.")

        return selected_device

    @staticmethod
    def _prepare_image(
        image: Union[str, Path, Image.Image, np.ndarray]
    ) -> Image.Image:
        """
        Convert an input image into a PIL RGB image.

        Supported inputs:
            - Image file path
            - PIL Image
            - NumPy array in HWC format
        """

        if isinstance(image, (str, Path)):
            image = Image.open(image)

        if isinstance(image, np.ndarray):
            if image.ndim == 2:
                image = Image.fromarray(image).convert("RGB")

            elif image.ndim == 3:
                if image.shape[2] == 1:
                    image = Image.fromarray(image[:, :, 0]).convert("RGB")

                elif image.shape[2] == 3:
                    image = Image.fromarray(image).convert("RGB")

                elif image.shape[2] == 4:
                    image = Image.fromarray(image).convert("RGB")

                else:
                    raise ValueError(
                        "NumPy image must have 1, 3, or 4 channels."
                    )
            else:
                raise ValueError(
                    "NumPy image must have 2 or 3 dimensions."
                )

        if not isinstance(image, Image.Image):
            raise TypeError(
                "Image must be a file path, PIL Image, or NumPy array."
            )

        return image.convert("RGB")

    def detect(
        self,
        image: Union[str, Path, Image.Image, np.ndarray],
    ) -> list[dict]:
        """
        Detect aircraft in an image.

        Args:
            image: Image path, PIL Image, or NumPy array.

        Returns:
            List of detections. Each detection contains:
                - bbox: [x_min, y_min, x_max, y_max]
                - confidence: Detection confidence
                - label: Detected text label
        """

        image = self._prepare_image(image)

        width, height = image.size

        # Prepare image and text inputs.
        inputs = self.processor(
            images=image,
            text=self.text_prompt,
            return_tensors="pt",
        ).to(self.device)

        # Run inference.
        with torch.inference_mode():
            outputs = self.model(**inputs)

        # Convert predictions into original image coordinates.
        results = self.processor.post_process_grounded_object_detection(
            outputs,
            input_ids=inputs.input_ids,
            threshold=self.box_threshold,
            text_threshold=self.text_threshold,
            target_sizes=[(height, width)],
        )

        result = results[0]

        detections = []

        boxes = result["boxes"].cpu().numpy()
        scores = result["scores"].cpu().numpy()

        # Retrieve string labels without triggering the FutureWarning
        if "text_labels" in result:
            labels = result["text_labels"]
        else:
            labels = result["labels"]

        for box, score, label in zip(boxes, scores, labels):

            x_min, y_min, x_max, y_max = box

            # Convert to integer pixel coordinates.
            x_min = int(np.clip(round(x_min), 0, width))
            y_min = int(np.clip(round(y_min), 0, height))
            x_max = int(np.clip(round(x_max), 0, width))
            y_max = int(np.clip(round(y_max), 0, height))

            # Reject invalid bounding boxes.
            if x_max <= x_min or y_max <= y_min:
                continue

            detections.append({
                "bbox": [x_min, y_min, x_max, y_max],
                "confidence": float(score),
                "label": str(label),
            })

        return detections
